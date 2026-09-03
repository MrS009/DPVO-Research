import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

from . import altcorr, fastba, lietorch
from . import projective_ops as pops
from .confidence_calibration import (
    calibrate_correlation_weights,
    validate_calibration_parameters,
)
from .cohort_gating import (
    gate_patch_cohort_weights,
    validate_cohort_gating_parameters,
)
from .lietorch import SE3
from .net import VONet
from .patchgraph import PatchGraph
from .utils import *

mp.set_start_method('spawn', True)


autocast = torch.cuda.amp.autocast
Id = SE3.Identity(1, device="cuda")


class DPVO:

    def __init__(self, cfg, network, ht=480, wd=640, viz=False, trace_logger=None):
        self.cfg = cfg
        self.trace_logger = trace_logger
        validate_calibration_parameters(
            float(self.cfg.CORR_WEIGHT_CALIBRATION_STRENGTH),
            float(self.cfg.CORR_WEIGHT_CALIBRATION_EPS),
            float(self.cfg.CORR_WEIGHT_CALIBRATION_MIN_SCALE),
        )
        if int(self.cfg.CORR_WEIGHT_CALIBRATION_START_FRAME) < 0:
            raise ValueError("Calibration start frame must be non-negative")
        validate_cohort_gating_parameters(
            self.cfg.PATCH_COHORT_GATING_MODE,
            int(self.cfg.PATCH_COHORT_GATING_WARMUP_UPDATES),
            float(self.cfg.PATCH_COHORT_GATING_INITIAL_SCALE),
            int(self.cfg.PATCH_COHORT_GATING_START_FRAME),
        )
        self.load_weights(network)
        self.is_initialized = False
        # ``is_initialized`` becomes true before DPVO's 12 bootstrap updates.
        # Keep a separate flag so the intervention cannot alter initialization.
        self._bootstrap_optimization_active = False
        self.enable_timing = False
        torch.set_num_threads(2)

        self.M = self.cfg.PATCHES_PER_FRAME
        self.N = self.cfg.BUFFER_SIZE

        self.ht = ht    # image height
        self.wd = wd    # image width

        DIM = self.DIM
        RES = self.RES

        ### state attributes ###
        self.tlist = []
        self.counter = 0

        # keep track of global-BA calls
        self.ran_global_ba = np.zeros(100000, dtype=bool)

        ht = ht // RES
        wd = wd // RES

        # dummy image for visualization
        self.image_ = torch.zeros(self.ht, self.wd, 3, dtype=torch.uint8, device="cpu")

        ### network attributes ###
        if self.cfg.MIXED_PRECISION:
            self.kwargs = kwargs = {"device": "cuda", "dtype": torch.half}
        else:
            self.kwargs = kwargs = {"device": "cuda", "dtype": torch.float}

        ### frame memory size ###
        self.pmem = self.mem = 36 # 32 was too small given default settings
        if self.cfg.LOOP_CLOSURE:
            self.last_global_ba = -1000 # keep track of time since last global opt
            self.pmem = self.cfg.MAX_EDGE_AGE # patch memory

        self.imap_ = torch.zeros(self.pmem, self.M, DIM, **kwargs)
        self.gmap_ = torch.zeros(self.pmem, self.M, 128, self.P, self.P, **kwargs)

        self.pg = PatchGraph(self.cfg, self.P, self.DIM, self.pmem, **kwargs)

        # classic backend
        if self.cfg.CLASSIC_LOOP_CLOSURE:
            self.load_long_term_loop_closure()

        self.fmap1_ = torch.zeros(1, self.mem, 128, ht // 1, wd // 1, **kwargs)
        self.fmap2_ = torch.zeros(1, self.mem, 128, ht // 4, wd // 4, **kwargs)

        # feature pyramid
        self.pyramid = (self.fmap1_, self.fmap2_)

        self.viewer = None
        if viz:
            self.start_viewer()

    def load_long_term_loop_closure(self):
        try:
            from .loop_closure.long_term import LongTermLoopClosure
            self.long_term_lc = LongTermLoopClosure(self.cfg, self.pg)
        except ModuleNotFoundError as e:
            self.cfg.CLASSIC_LOOP_CLOSURE = False
            print(f"WARNING: {e}")

    def load_weights(self, network):
        # load network from checkpoint file
        if isinstance(network, str):
            from collections import OrderedDict
            state_dict = torch.load(network)
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                if "update.lmbda" not in k:
                    new_state_dict[k.replace('module.', '')] = v
            
            self.network = VONet()
            self.network.load_state_dict(new_state_dict)

        else:
            self.network = network

        # steal network attributes
        self.DIM = self.network.DIM
        self.RES = self.network.RES
        self.P = self.network.P

        self.network.cuda()
        self.network.eval()

    def start_viewer(self):
        from dpviewer import Viewer

        intrinsics_ = torch.zeros(1, 4, dtype=torch.float32, device="cuda")

        self.viewer = Viewer(
            self.image_,
            self.pg.poses_,
            self.pg.points_,
            self.pg.colors_,
            intrinsics_)

    @property
    def poses(self):
        return self.pg.poses_.view(1, self.N, 7)

    @property
    def patches(self):
        return self.pg.patches_.view(1, self.N*self.M, 3, 3, 3)

    @property
    def intrinsics(self):
        return self.pg.intrinsics_.view(1, self.N, 4)

    @property
    def ix(self):
        return self.pg.index_.view(-1)

    @property
    def imap(self):
        return self.imap_.view(1, self.pmem * self.M, self.DIM)

    @property
    def gmap(self):
        return self.gmap_.view(1, self.pmem * self.M, 128, 3, 3)

    @property
    def n(self):
        return self.pg.n

    @n.setter
    def n(self, val):
        self.pg.n = val

    @property
    def m(self):
        return self.pg.m

    @m.setter
    def m(self, val):
        self.pg.m = val

    def get_pose(self, t):
        if t in self.traj:
            return SE3(self.traj[t])

        t0, dP = self.pg.delta[t]
        return dP * self.get_pose(t0)

    def terminate(self):

        if self.cfg.CLASSIC_LOOP_CLOSURE:
            self.long_term_lc.terminate(self.n)

        if self.cfg.LOOP_CLOSURE:
            self.append_factors(*self.pg.edges_loop())

        for _ in range(12):
            self.ran_global_ba[self.n] = False
            self.update()

        """ interpolate missing poses """
        self.traj = {}
        for i in range(self.n):
            self.traj[self.pg.tstamps_[i]] = self.pg.poses_[i]

        poses = [self.get_pose(t) for t in range(self.counter)]
        poses = lietorch.stack(poses, dim=0)
        poses = poses.inv().data.cpu().numpy()
        tstamps = np.array(self.tlist, dtype=np.float64)
        if self.viewer is not None:
            self.viewer.join()

        # Poses: x y z qx qy qz qw
        return poses, tstamps

    def corr(self, coords, indicies=None):
        """ local correlation volume """
        ii, jj = indicies if indicies is not None else (self.pg.kk, self.pg.jj)
        ii1 = ii % (self.M * self.pmem)
        jj1 = jj % (self.mem)
        corr1 = altcorr.corr(self.gmap, self.pyramid[0], coords / 1, ii1, jj1, 3)
        corr2 = altcorr.corr(self.gmap, self.pyramid[1], coords / 4, ii1, jj1, 3)
        return torch.stack([corr1, corr2], -1).view(1, len(ii), -1)

    def reproject(self, indicies=None):
        """ reproject patch k from i -> j """
        (ii, jj, kk) = indicies if indicies is not None else (self.pg.ii, self.pg.jj, self.pg.kk)
        coords = pops.transform(SE3(self.poses), self.patches, self.intrinsics, ii, jj, kk)
        return coords.permute(0, 1, 4, 2, 3).contiguous()

    def append_factors(self, ii, jj):
        self.pg.jj = torch.cat([self.pg.jj, jj])
        self.pg.kk = torch.cat([self.pg.kk, ii])
        self.pg.ii = torch.cat([self.pg.ii, self.ix[ii]])

        net = torch.zeros(1, len(ii), self.DIM, **self.kwargs)
        self.pg.net = torch.cat([self.pg.net, net], dim=1)

    def remove_factors(self, m, store: bool):
        assert self.pg.ii.numel() == self.pg.weight.shape[1]
        if store:
            self.pg.ii_inac = torch.cat((self.pg.ii_inac, self.pg.ii[m]))
            self.pg.jj_inac = torch.cat((self.pg.jj_inac, self.pg.jj[m]))
            self.pg.kk_inac = torch.cat((self.pg.kk_inac, self.pg.kk[m]))
            self.pg.weight_inac = torch.cat((self.pg.weight_inac, self.pg.weight[:,m]), dim=1)
            self.pg.target_inac = torch.cat((self.pg.target_inac, self.pg.target[:,m]), dim=1)
        self.pg.weight = self.pg.weight[:,~m]
        self.pg.target = self.pg.target[:,~m]

        self.pg.ii = self.pg.ii[~m]
        self.pg.jj = self.pg.jj[~m]
        self.pg.kk = self.pg.kk[~m]
        self.pg.net = self.pg.net[:,~m]
        assert self.pg.ii.numel() == self.pg.weight.shape[1]

    def motion_probe(self):
        """ kinda hacky way to ensure enough motion for initialization """
        kk = torch.arange(self.m-self.M, self.m, device="cuda")
        jj = self.n * torch.ones_like(kk)
        ii = self.ix[kk]

        net = torch.zeros(1, len(ii), self.DIM, **self.kwargs)
        coords = self.reproject(indicies=(ii, jj, kk))

        with autocast(enabled=self.cfg.MIXED_PRECISION):
            corr = self.corr(coords, indicies=(kk, jj))
            ctx = self.imap[:,kk % (self.M * self.pmem)]
            net, (delta, weight, _) = \
                self.network.update(net, ctx, corr, None, ii, jj, kk)

        return torch.quantile(delta.norm(dim=-1).float(), 0.5)

    def motionmag(self, i, j):
        k = (self.pg.ii == i) & (self.pg.jj == j)
        ii = self.pg.ii[k]
        jj = self.pg.jj[k]
        kk = self.pg.kk[k]

        flow, _ = pops.flow_mag(SE3(self.poses), self.patches, self.intrinsics, ii, jj, kk, beta=0.5)
        return flow.mean().item()

    def keyframe(self):

        i = self.n - self.cfg.KEYFRAME_INDEX - 1
        j = self.n - self.cfg.KEYFRAME_INDEX + 1
        m = self.motionmag(i, j) + self.motionmag(j, i)
        motion = m / 2
        candidate_k = self.n - self.cfg.KEYFRAME_INDEX
        candidate_input_frame = int(self.pg.tstamps_[candidate_k])
        graph_n_before = self.n
        removed = False

        if motion < self.cfg.KEYFRAME_THRESH:
            k = candidate_k
            t0 = self.pg.tstamps_[k-1]
            t1 = self.pg.tstamps_[k]
            removed = True

            dP = SE3(self.pg.poses_[k]) * SE3(self.pg.poses_[k-1]).inv()
            self.pg.delta[t1] = (t0, dP)

            to_remove = (self.pg.ii == k) | (self.pg.jj == k)
            self.remove_factors(to_remove, store=False)

            self.pg.kk[self.pg.ii > k] -= self.M
            self.pg.ii[self.pg.ii > k] -= 1
            self.pg.jj[self.pg.jj > k] -= 1

            for i in range(k, self.n-1):
                self.pg.tstamps_[i] = self.pg.tstamps_[i+1]
                self.pg.colors_[i] = self.pg.colors_[i+1]
                self.pg.poses_[i] = self.pg.poses_[i+1]
                self.pg.patches_[i] = self.pg.patches_[i+1]
                self.pg.intrinsics_[i] = self.pg.intrinsics_[i+1]

                self.imap_[i % self.pmem] = self.imap_[(i+1) % self.pmem]
                self.gmap_[i % self.pmem] = self.gmap_[(i+1) % self.pmem]
                self.fmap1_[0,i%self.mem] = self.fmap1_[0,(i+1)%self.mem]
                self.fmap2_[0,i%self.mem] = self.fmap2_[0,(i+1)%self.mem]

            self.n -= 1
            self.m-= self.M

            if self.cfg.CLASSIC_LOOP_CLOSURE:
                self.long_term_lc.keyframe(k)

        to_remove = self.ix[self.pg.kk] < self.n - self.cfg.REMOVAL_WINDOW # Remove edges falling outside the optimization window
        if self.cfg.LOOP_CLOSURE:
            # ...unless they are being used for loop closure
            lc_edges = ((self.pg.jj - self.pg.ii) > 30) & (self.pg.jj > (self.n - self.cfg.OPTIMIZATION_WINDOW))
            to_remove = to_remove & ~lc_edges
        self.remove_factors(to_remove, store=True)

        if self.trace_logger is not None:
            self.trace_logger.record_keyframe_decision(
                input_frame_id=int(self.counter - 1),
                graph_n_before=int(graph_n_before),
                graph_n_after=int(self.n),
                candidate_graph_index=int(candidate_k),
                candidate_input_frame=candidate_input_frame,
                motion=float(motion),
                threshold=float(self.cfg.KEYFRAME_THRESH),
                removed=removed,
                active_edges_after=int(self.pg.ii.numel()),
            )

    def __run_global_BA(self):
        """ Global bundle adjustment
         Includes both active and inactive edges """
        full_target = torch.cat((self.pg.target_inac, self.pg.target), dim=1)
        full_weight = torch.cat((self.pg.weight_inac, self.pg.weight), dim=1)
        full_ii = torch.cat((self.pg.ii_inac, self.pg.ii))
        full_jj = torch.cat((self.pg.jj_inac, self.pg.jj))
        full_kk = torch.cat((self.pg.kk_inac, self.pg.kk))

        self.pg.normalize()
        lmbda = torch.as_tensor([1e-4], device="cuda")
        t0 = self.pg.ii.min().item()
        fastba.BA(self.poses, self.patches, self.intrinsics,
            full_target, full_weight, lmbda, full_ii, full_jj, full_kk, t0, self.n, M=self.M, iterations=2, eff_impl=True)
        self.ran_global_ba[self.n] = True

    @staticmethod
    def _trace_quantile(values, q):
        values = values.detach().float().reshape(-1)
        if values.numel() == 0:
            return float("nan")
        values = values[torch.isfinite(values)]
        if values.numel() == 0:
            return float("nan")
        return float(torch.quantile(values, q).item())

    @staticmethod
    def _trace_normalized_entropy(values):
        values = values.detach().float()
        if values.shape[-1] <= 1:
            return torch.zeros(values.shape[:-1], device=values.device)
        probability = torch.softmax(values, dim=-1)
        entropy = -(probability * probability.clamp_min(1e-12).log()).sum(dim=-1)
        return entropy / np.log(values.shape[-1])

    def _record_mechanism_update(
        self,
        *,
        frame_id,
        coords_before,
        corr,
        delta,
        weight,
        pre_cohort_weight,
        effective_weight,
        calibration_diagnostics,
        calibration_active,
        cohort_diagnostics,
        cohort_gating_active,
        target,
        ii,
        jj,
        kk,
        poses_before,
        disparities_before,
        valid_depth_before,
        pose_jacobian_i,
        pose_jacobian_j,
        depth_jacobian,
        ba_mode,
        ba_failed,
    ):
        """Compute research-only edge and BA diagnostics for one update."""
        center = self.P // 2
        num_edges = int(ii.numel())
        if num_edges == 0:
            return

        coords_before_center = coords_before[..., center, center][0].float()
        coords_after = self.reproject()
        coords_after_center = coords_after[..., center, center][0].float()
        _, valid_depth_after_grid = pops.transform(
            SE3(self.poses),
            self.patches,
            self.intrinsics,
            ii,
            jj,
            kk,
            valid=True,
        )
        valid_depth_after = valid_depth_after_grid[0, :, center, center] > 0.5

        corr_values = corr[0].float()
        corr_top2 = torch.topk(corr_values, k=2, dim=-1).values
        corr_levels = corr_values.reshape(num_edges, -1, 2)
        corr_level0 = corr_levels[..., 0]
        corr_level1 = corr_levels[..., 1]
        corr_level0_top2 = torch.topk(corr_level0, k=2, dim=-1).values
        corr_level1_top2 = torch.topk(corr_level1, k=2, dim=-1).values

        weight_values = weight[0].float()
        pre_cohort_weight_values = pre_cohort_weight[0].float()
        effective_weight_values = effective_weight[0].float()
        delta_values = delta[0].float()
        target_values = target[0].float()
        finite_weight = torch.nan_to_num(
            weight_values, nan=0.0, posinf=0.0, neginf=0.0
        ).clamp_min(0.0)
        finite_effective_weight = torch.nan_to_num(
            effective_weight_values, nan=0.0, posinf=0.0, neginf=0.0
        ).clamp_min(0.0)
        edge_confidence = finite_weight.mean(dim=-1)
        pre_cohort_edge_confidence = torch.nan_to_num(
            pre_cohort_weight_values, nan=0.0, posinf=0.0, neginf=0.0
        ).clamp_min(0.0).mean(dim=-1)
        effective_edge_confidence = finite_effective_weight.mean(dim=-1)
        corr_abs_mean = calibration_diagnostics["corr_abs_mean"][0].float()
        corr_entropy = calibration_diagnostics["corr_entropy"][0].float()
        corr_concentration = calibration_diagnostics["corr_concentration"][0].float()
        confidence_over_corr = calibration_diagnostics[
            "confidence_over_corr"
        ][0].float()
        overconfidence_risk = calibration_diagnostics[
            "overconfidence_risk"
        ][0].float()
        calibration_scale = calibration_diagnostics["calibration_scale"][0].float()
        pre_normalization_confidence = calibration_diagnostics[
            "pre_normalization_confidence"
        ][0].float()
        calibration_normalization_factor = calibration_diagnostics[
            "normalization_factor"
        ][0].float()
        calibration_total_preservation_ratio = calibration_diagnostics[
            "total_preservation_ratio"
        ][0].float()
        calibration_total_preservation_abs_error = calibration_diagnostics[
            "total_preservation_abs_error"
        ][0].float()
        cohort_age = cohort_diagnostics["cohort_age"].float()
        cohort_gate_scale = cohort_diagnostics["cohort_gate_scale"].float()
        pose_jacobian_i = pose_jacobian_i[0].float()
        pose_jacobian_j = pose_jacobian_j[0].float()
        depth_jacobian = depth_jacobian[0].float()

        patch_centers = self.patches[0, kk, :, center, center].float()
        patch_xy = patch_centers[:, :2]
        disparities_after = self.pg.patches_[
            :self.n, :, 2, center, center
        ].detach().float()
        edge_disparity_before = disparities_before.reshape(-1)[kk]
        edge_disparity_after = disparities_after.reshape(-1)[kk]
        disparity_relative_change = (
            (edge_disparity_after - edge_disparity_before).abs()
            / edge_disparity_before.abs().clamp_min(1e-6)
        )

        feature_height = self.ht // self.RES
        feature_width = self.wd // self.RES

        def in_bounds(coords):
            return (
                torch.isfinite(coords).all(dim=-1)
                & (coords[:, 0] >= 0)
                & (coords[:, 0] < feature_width)
                & (coords[:, 1] >= 0)
                & (coords[:, 1] < feature_height)
            )

        def border_margin(coords):
            return torch.stack(
                (
                    coords[:, 0],
                    coords[:, 1],
                    (feature_width - 1) - coords[:, 0],
                    (feature_height - 1) - coords[:, 1],
                ),
                dim=-1,
            ).min(dim=-1).values

        in_bounds_before = in_bounds(coords_before_center)
        in_bounds_after = in_bounds(coords_after_center)
        pre_residual = target_values - coords_before_center
        post_residual = target_values - coords_after_center
        pre_residual_norm = pre_residual.norm(dim=-1)
        post_residual_norm = post_residual.norm(dim=-1)

        poses_after = self.pg.poses_[:self.n].detach().float()
        translation_update = (
            poses_after[:, :3] - poses_before[:, :3]
        ).norm(dim=-1)
        quaternion_before = F.normalize(poses_before[:, 3:7].float(), dim=-1)
        quaternion_after = F.normalize(poses_after[:, 3:7], dim=-1)
        quaternion_dot = (
            quaternion_before * quaternion_after
        ).sum(dim=-1).abs().clamp(max=1.0)
        rotation_update = 2.0 * torch.acos(quaternion_dot)

        confidence_sum = edge_confidence.sum()
        pre_normalization_confidence_sum = pre_normalization_confidence.sum()
        effective_confidence_sum = effective_edge_confidence.sum()
        effective_relative_scale = torch.where(
            edge_confidence > 1e-12,
            effective_edge_confidence / edge_confidence,
            torch.ones_like(effective_edge_confidence),
        )
        effective_support = confidence_sum.square() / (
            edge_confidence.square().sum() + 1e-12
        )
        calibrated_effective_support = effective_confidence_sum.square() / (
            effective_edge_confidence.square().sum() + 1e-12
        )

        spatial_weight = edge_confidence / confidence_sum.clamp_min(1e-12)
        spatial_mean = (spatial_weight[:, None] * patch_xy).sum(dim=0)
        spatial_delta = patch_xy - spatial_mean
        spatial_covariance = (
            spatial_weight[:, None, None]
            * spatial_delta[:, :, None]
            * spatial_delta[:, None, :]
        ).sum(dim=0)
        spatial_eigenvalues = torch.linalg.eigvalsh(spatial_covariance.float())

        finite_pose_jacobian_j = torch.nan_to_num(
            pose_jacobian_j, nan=0.0, posinf=0.0, neginf=0.0
        )
        pose_information = torch.einsum(
            "eai,ea,eaj->ij",
            finite_pose_jacobian_j,
            finite_weight,
            finite_pose_jacobian_j,
        ) / max(num_edges, 1)
        pose_information_eigenvalues = torch.linalg.eigvalsh(
            pose_information
        ).clamp_min(0.0)
        effective_pose_information = torch.einsum(
            "eai,ea,eaj->ij",
            finite_pose_jacobian_j,
            finite_effective_weight,
            finite_pose_jacobian_j,
        ) / max(num_edges, 1)
        effective_pose_information_eigenvalues = torch.linalg.eigvalsh(
            effective_pose_information
        ).clamp_min(0.0)

        unique_patches, patch_inverse = torch.unique(kk, return_inverse=True)
        patch_confidence_sum = torch.zeros(
            unique_patches.numel(), device=kk.device, dtype=edge_confidence.dtype
        )
        patch_edge_count = torch.zeros_like(patch_confidence_sum)
        patch_confidence_sum.scatter_add_(0, patch_inverse, edge_confidence)
        patch_edge_count.scatter_add_(0, patch_inverse, torch.ones_like(edge_confidence))
        patch_confidence = patch_confidence_sum / patch_edge_count.clamp_min(1.0)
        patch_effective_support = patch_confidence.sum().square() / (
            patch_confidence.square().sum() + 1e-12
        )

        ii_cpu = ii.detach().cpu().numpy()
        jj_cpu = jj.detach().cpu().numpy()
        source_input_frame = self.pg.tstamps_[ii_cpu].copy()
        target_input_frame = self.pg.tstamps_[jj_cpu].copy()

        raw_confidence_weighted_post_residual_mean = (
            edge_confidence * post_residual_norm
        ).sum() / confidence_sum.clamp_min(1e-12)
        effective_confidence_weighted_post_residual_mean = (
            effective_edge_confidence * post_residual_norm
        ).sum() / effective_confidence_sum.clamp_min(1e-12)

        edge_data = {
            "ii": ii,
            "jj": jj,
            "kk": kk,
            "source_input_frame": source_input_frame,
            "target_input_frame": target_input_frame,
            "patch_index": kk.remainder(self.M),
            "patch_age": (self.n - 1 - ii).float(),
            "cohort_age": cohort_age,
            "cohort_gate_scale": cohort_gate_scale,
            "temporal_gap": (jj - ii).abs().float(),
            "patch_x": patch_xy[:, 0],
            "patch_y": patch_xy[:, 1],
            "patch_border_margin": border_margin(patch_xy),
            "patch_disparity_before": edge_disparity_before,
            "patch_disparity_after": edge_disparity_after,
            "disparity_relative_change": disparity_relative_change,
            "corr_mean": corr_values.mean(dim=-1),
            "corr_std": corr_values.std(dim=-1, unbiased=False),
            "corr_abs_mean": corr_abs_mean,
            "corr_peak": corr_top2[:, 0],
            "corr_peak_margin": corr_top2[:, 0] - corr_top2[:, 1],
            "corr_entropy": corr_entropy,
            "corr_level0_peak": corr_level0_top2[:, 0],
            "corr_level0_peak_margin": (
                corr_level0_top2[:, 0] - corr_level0_top2[:, 1]
            ),
            "corr_level0_entropy": self._trace_normalized_entropy(corr_level0),
            "corr_level1_peak": corr_level1_top2[:, 0],
            "corr_level1_peak_margin": (
                corr_level1_top2[:, 0] - corr_level1_top2[:, 1]
            ),
            "corr_level1_entropy": self._trace_normalized_entropy(corr_level1),
            "delta_x": delta_values[:, 0],
            "delta_y": delta_values[:, 1],
            "delta_norm": delta_values.norm(dim=-1),
            "weight_x": weight_values[:, 0],
            "weight_y": weight_values[:, 1],
            "weight_mean": edge_confidence,
            "weight_min": weight_values.min(dim=-1).values,
            "pre_cohort_weight_x": pre_cohort_weight_values[:, 0],
            "pre_cohort_weight_y": pre_cohort_weight_values[:, 1],
            "pre_cohort_weight_mean": pre_cohort_edge_confidence,
            "effective_weight_x": effective_weight_values[:, 0],
            "effective_weight_y": effective_weight_values[:, 1],
            "effective_weight_mean": effective_edge_confidence,
            "effective_weight_min": effective_weight_values.min(dim=-1).values,
            "corr_concentration": corr_concentration,
            "confidence_over_corr": confidence_over_corr,
            "overconfidence_risk": overconfidence_risk,
            "calibration_scale": calibration_scale,
            "pre_normalization_confidence": pre_normalization_confidence,
            "effective_relative_scale": effective_relative_scale,
            "pose_jacobian_i_norm": pose_jacobian_i.norm(dim=(-2, -1)),
            "pose_jacobian_j_norm": pose_jacobian_j.norm(dim=(-2, -1)),
            "depth_jacobian_norm": depth_jacobian.norm(dim=(-2, -1)),
            "pose_information_trace": (
                finite_weight
                * finite_pose_jacobian_j.square().sum(dim=-1)
            ).sum(dim=-1),
            "effective_pose_information_trace": (
                finite_effective_weight
                * finite_pose_jacobian_j.square().sum(dim=-1)
            ).sum(dim=-1),
            "coords_before": coords_before_center,
            "coords_after": coords_after_center,
            "target": target_values,
            "pre_residual_norm": pre_residual_norm,
            "post_residual_norm": post_residual_norm,
            "raw_confidence_times_post_residual": (
                edge_confidence * post_residual_norm
            ),
            "effective_confidence_times_post_residual": (
                effective_edge_confidence * post_residual_norm
            ),
            "in_bounds_before": in_bounds_before,
            "in_bounds_after": in_bounds_after,
            "valid_depth_before": valid_depth_before,
            "valid_depth_after": valid_depth_after,
            "projection_border_margin_before": border_margin(coords_before_center),
            "projection_border_margin_after": border_margin(coords_after_center),
            "geometric_flow_before": (coords_before_center - patch_xy).norm(dim=-1),
            "geometric_flow_after": (coords_after_center - patch_xy).norm(dim=-1),
        }
        update_data = {
            "calibration_active": bool(calibration_active),
            "calibration_strength_applied": (
                float(self.cfg.CORR_WEIGHT_CALIBRATION_STRENGTH)
                if calibration_active
                else 0.0
            ),
            "calibration_preserve_total_active": bool(
                calibration_active
                and self.cfg.CORR_WEIGHT_CALIBRATION_PRESERVE_TOTAL
            ),
            "cohort_gating_active": bool(cohort_gating_active),
            "cohort_gating_warmup_updates": (
                int(self.cfg.PATCH_COHORT_GATING_WARMUP_UPDATES)
                if cohort_gating_active
                else 0
            ),
            "cohort_gating_initial_scale": (
                float(self.cfg.PATCH_COHORT_GATING_INITIAL_SCALE)
                if cohort_gating_active
                else 1.0
            ),
            "calibration_normalization_factor": (
                calibration_normalization_factor
            ),
            "calibration_total_preservation_ratio": (
                calibration_total_preservation_ratio
            ),
            "calibration_total_preservation_abs_error": (
                calibration_total_preservation_abs_error
            ),
            "confidence_sum": confidence_sum,
            "pre_normalization_confidence_sum": (
                pre_normalization_confidence_sum
            ),
            "pre_normalization_confidence_sum_ratio": (
                pre_normalization_confidence_sum
                / confidence_sum.clamp_min(1e-12)
            ),
            "effective_confidence_sum": effective_confidence_sum,
            "pre_cohort_confidence_sum": pre_cohort_edge_confidence.sum(),
            "cohort_suppressed_confidence_sum": (
                pre_cohort_edge_confidence - effective_edge_confidence
            ).clamp_min(0.0).sum(),
            "cohort_suppressed_confidence_fraction": (
                (pre_cohort_edge_confidence - effective_edge_confidence)
                .clamp_min(0.0)
                .sum()
                / pre_cohort_edge_confidence.sum().clamp_min(1e-12)
            ),
            "effective_confidence_sum_ratio": (
                effective_confidence_sum / confidence_sum.clamp_min(1e-12)
            ),
            "effective_support": effective_support,
            "effective_support_ratio": effective_support / max(num_edges, 1),
            "calibrated_effective_support": calibrated_effective_support,
            "calibrated_effective_support_ratio": (
                calibrated_effective_support / max(num_edges, 1)
            ),
            "calibration_affected_fraction": (
                calibration_scale < 1.0 - 1e-6
            ).float().mean(),
            "calibration_scale_below_099_fraction": (
                calibration_scale < 0.99
            ).float().mean(),
            "calibration_scale_below_090_fraction": (
                calibration_scale < 0.90
            ).float().mean(),
            "calibration_scale_below_075_fraction": (
                calibration_scale < 0.75
            ).float().mean(),
            "calibration_min_scale_fraction": (
                calibration_scale
                <= float(self.cfg.CORR_WEIGHT_CALIBRATION_MIN_SCALE) + 1e-6
            ).float().mean(),
            "effective_downweighted_fraction": (
                effective_relative_scale < 1.0 - 1e-6
            ).float().mean(),
            "effective_upweighted_fraction": (
                effective_relative_scale > 1.0 + 1e-6
            ).float().mean(),
            "num_unique_patches": unique_patches.numel(),
            "patch_effective_support": patch_effective_support,
            "patch_effective_support_ratio": (
                patch_effective_support / max(unique_patches.numel(), 1)
            ),
            "low_confidence_patch_fraction_010": (
                patch_confidence < 0.10
            ).float().mean(),
            "low_confidence_patch_fraction_025": (
                patch_confidence < 0.25
            ).float().mean(),
            "low_confidence_patch_fraction_050": (
                patch_confidence < 0.50
            ).float().mean(),
            "low_weight_fraction_010": (edge_confidence < 0.10).float().mean(),
            "low_weight_fraction_025": (edge_confidence < 0.25).float().mean(),
            "low_weight_fraction_050": (edge_confidence < 0.50).float().mean(),
            "raw_confidence_weighted_post_residual_mean": (
                raw_confidence_weighted_post_residual_mean
            ),
            "effective_confidence_weighted_post_residual_mean": (
                effective_confidence_weighted_post_residual_mean
            ),
            "spatial_covariance_min_eigenvalue": spatial_eigenvalues[0],
            "spatial_covariance_max_eigenvalue": spatial_eigenvalues[-1],
            "spatial_covariance_eigenvalue_ratio": (
                spatial_eigenvalues[0]
                / spatial_eigenvalues[-1].clamp_min(1e-12)
            ),
            "pose_information_min_eigenvalue": pose_information_eigenvalues[0],
            "pose_information_max_eigenvalue": pose_information_eigenvalues[-1],
            "pose_information_eigenvalue_ratio": (
                pose_information_eigenvalues[0]
                / pose_information_eigenvalues[-1].clamp_min(1e-12)
            ),
            "pose_information_trace": torch.trace(pose_information),
            "effective_pose_information_min_eigenvalue": (
                effective_pose_information_eigenvalues[0]
            ),
            "effective_pose_information_max_eigenvalue": (
                effective_pose_information_eigenvalues[-1]
            ),
            "effective_pose_information_eigenvalue_ratio": (
                effective_pose_information_eigenvalues[0]
                / effective_pose_information_eigenvalues[-1].clamp_min(1e-12)
            ),
            "effective_pose_information_trace": torch.trace(
                effective_pose_information
            ),
            "pose_translation_update_median": self._trace_quantile(
                translation_update, 0.50
            ),
            "pose_translation_update_q90": self._trace_quantile(
                translation_update, 0.90
            ),
            "pose_translation_update_max": self._trace_quantile(
                translation_update, 1.00
            ),
            "pose_rotation_update_median": self._trace_quantile(
                rotation_update, 0.50
            ),
            "pose_rotation_update_q90": self._trace_quantile(
                rotation_update, 0.90
            ),
            "pose_rotation_update_max": self._trace_quantile(
                rotation_update, 1.00
            ),
            "graph_unique_source_frames": torch.unique(ii).numel(),
            "graph_unique_target_frames": torch.unique(jj).numel(),
        }

        self.trace_logger.record_mechanism_update(
            frame_id=frame_id,
            graph_n=self.n,
            ba_mode=ba_mode,
            ba_failed=ba_failed,
            edge_data=edge_data,
            update_data=update_data,
        )

    def update(self):
        frame_id = int(self.counter - 1)
        trace_mechanism = (
            self.trace_logger is not None
            and self.trace_logger.should_record_mechanism(frame_id)
        )

        with Timer("other", enabled=self.enable_timing):
            coords = self.reproject()

            with autocast(enabled=True):
                corr = self.corr(coords)
                ctx = self.imap[:, self.pg.kk % (self.M * self.pmem)]
                self.pg.net, (delta, weight, _) = \
                    self.network.update(self.pg.net, ctx, corr, None, self.pg.ii, self.pg.jj, self.pg.kk)

            lmbda = torch.as_tensor([1e-4], device="cuda")
            # Preserve the network output for diagnostics; only the effective
            # weight below is stored in the graph and passed to bundle adjustment.
            raw_weight = weight.float()
            calibration_diagnostics = None
            calibration_active = bool(
                self.cfg.CORR_WEIGHT_CALIBRATION
                and frame_id >= int(self.cfg.CORR_WEIGHT_CALIBRATION_START_FRAME)
            )
            if calibration_active or trace_mechanism:
                applied_strength = (
                    float(self.cfg.CORR_WEIGHT_CALIBRATION_STRENGTH)
                    if calibration_active
                    else 0.0
                )
                weight, calibration_diagnostics = calibrate_correlation_weights(
                    corr,
                    raw_weight,
                    strength=applied_strength,
                    epsilon=float(self.cfg.CORR_WEIGHT_CALIBRATION_EPS),
                    min_scale=float(self.cfg.CORR_WEIGHT_CALIBRATION_MIN_SCALE),
                    preserve_total=bool(
                        calibration_active
                        and self.cfg.CORR_WEIGHT_CALIBRATION_PRESERVE_TOTAL
                    ),
                )
            else:
                weight = raw_weight

            # The cohort gate is deliberately applied after any legacy
            # calibration and immediately before BA. It changes neither Patch
            # sampling nor the network's recurrent matching update.
            pre_cohort_weight = weight
            cohort_gating_active = bool(
                self.cfg.PATCH_COHORT_GATING
                and self.is_initialized
                and not self._bootstrap_optimization_active
                and frame_id >= int(self.cfg.PATCH_COHORT_GATING_START_FRAME)
            )
            cohort_diagnostics = None
            if cohort_gating_active or trace_mechanism:
                weight, cohort_diagnostics = gate_patch_cohort_weights(
                    pre_cohort_weight,
                    self.pg.ii,
                    current_graph_frame=self.n - 1,
                    enabled=cohort_gating_active,
                    mode=self.cfg.PATCH_COHORT_GATING_MODE,
                    warmup_updates=int(
                        self.cfg.PATCH_COHORT_GATING_WARMUP_UPDATES
                    ),
                    initial_scale=float(
                        self.cfg.PATCH_COHORT_GATING_INITIAL_SCALE
                    ),
                )
            else:
                weight = pre_cohort_weight
            target = coords[...,self.P//2,self.P//2] + delta.float()

        self.pg.target = target
        self.pg.weight = weight

        trace_context = None
        if trace_mechanism:
            center = self.P // 2
            _, valid_depth_before, jacobians_before = pops.transform(
                SE3(self.poses),
                self.patches,
                self.intrinsics,
                self.pg.ii,
                self.pg.jj,
                self.pg.kk,
                jacobian=True,
            )
            trace_context = {
                "frame_id": frame_id,
                "coords_before": coords,
                "corr": corr,
                "delta": delta,
                "weight": raw_weight,
                "pre_cohort_weight": pre_cohort_weight,
                "effective_weight": weight,
                "calibration_diagnostics": calibration_diagnostics,
                "calibration_active": calibration_active,
                "cohort_diagnostics": cohort_diagnostics,
                "cohort_gating_active": cohort_gating_active,
                "target": target,
                "ii": self.pg.ii.detach().clone(),
                "jj": self.pg.jj.detach().clone(),
                "kk": self.pg.kk.detach().clone(),
                "poses_before": self.pg.poses_[:self.n].detach().clone(),
                "disparities_before": self.pg.patches_[
                    :self.n, :, 2, center, center
                ].detach().clone(),
                "valid_depth_before": valid_depth_before[0] > 0.5,
                "pose_jacobian_i": jacobians_before[0],
                "pose_jacobian_j": jacobians_before[1],
                "depth_jacobian": jacobians_before[2],
            }

        with Timer("BA", enabled=self.enable_timing):
            ba_mode = "local"
            ba_failed = False
            try:
                # run global bundle adjustment if there exist long-range edges
                if (self.pg.ii < self.n - self.cfg.REMOVAL_WINDOW - 1).any() and not self.ran_global_ba[self.n]:
                    ba_mode = "global"
                    self.__run_global_BA()
                else:
                    t0 = self.n - self.cfg.OPTIMIZATION_WINDOW if self.is_initialized else 1
                    t0 = max(t0, 1)
                    fastba.BA(self.poses, self.patches, self.intrinsics, 
                        target, weight, lmbda, self.pg.ii, self.pg.jj, self.pg.kk, t0, self.n, M=self.M, iterations=2, eff_impl=False)
            except:
                ba_failed = True
                print("Warning BA failed...")

            if trace_context is not None:
                self._record_mechanism_update(
                    **trace_context,
                    ba_mode=ba_mode,
                    ba_failed=ba_failed,
                )

            points = pops.point_cloud(SE3(self.poses), self.patches[:, :self.m], self.intrinsics, self.ix[:self.m])
            points = (points[...,1,1,:3] / points[...,1,1,3:]).reshape(-1, 3)
            self.pg.points_[:len(points)] = points[:]

    def __edges_forw(self):
        r=self.cfg.PATCH_LIFETIME
        t0 = self.M * max((self.n - r), 0)
        t1 = self.M * max((self.n - 1), 0)
        return flatmeshgrid(
            torch.arange(t0, t1, device="cuda"),
            torch.arange(self.n-1, self.n, device="cuda"), indexing='ij')

    def __edges_back(self):
        r=self.cfg.PATCH_LIFETIME
        t0 = self.M * max((self.n - 1), 0)
        t1 = self.M * max((self.n - 0), 0)
        return flatmeshgrid(torch.arange(t0, t1, device="cuda"),
            torch.arange(max(self.n-r, 0), self.n, device="cuda"), indexing='ij')

    def __call__(self, tstamp, image, intrinsics):
        """ track new frame """

        if self.cfg.CLASSIC_LOOP_CLOSURE:
            self.long_term_lc(image, self.n)

        if (self.n+1) >= self.N:
            raise Exception(f'The buffer size is too small. You can increase it using "--opts BUFFER_SIZE={self.N*2}"')

        if self.viewer is not None:
            self.viewer.update_image(image.contiguous())

        image = 2 * (image[None,None] / 255.0) - 0.5
        
        with autocast(enabled=self.cfg.MIXED_PRECISION):
            fmap, gmap, imap, patches, _, clr = \
                self.network.patchify(image,
                    patches_per_image=self.cfg.PATCHES_PER_FRAME, 
                    centroid_sel_strat=self.cfg.CENTROID_SEL_STRAT, 
                    return_color=True)

        ### update state attributes ###
        self.tlist.append(tstamp)
        self.pg.tstamps_[self.n] = self.counter
        self.pg.intrinsics_[self.n] = intrinsics / self.RES

        # color info for visualization
        clr = (clr[0,:,[2,1,0]] + 0.5) * (255.0 / 2)
        self.pg.colors_[self.n] = clr.to(torch.uint8)

        self.pg.index_[self.n + 1] = self.n + 1
        self.pg.index_map_[self.n + 1] = self.m + self.M

        if self.n > 1:
            if self.cfg.MOTION_MODEL == 'DAMPED_LINEAR':
                P1 = SE3(self.pg.poses_[self.n-1])
                P2 = SE3(self.pg.poses_[self.n-2])

                # To deal with varying camera hz
                *_, a,b,c = [1]*3 + self.tlist
                fac = (c-b) / (b-a)

                xi = self.cfg.MOTION_DAMPING * fac * (P1 * P2.inv()).log()
                tvec_qvec = (SE3.exp(xi) * P1).data
                self.pg.poses_[self.n] = tvec_qvec
            else:
                tvec_qvec = self.poses[self.n-1]
                self.pg.poses_[self.n] = tvec_qvec

        # TODO better depth initialization
        random_depth_draw = torch.rand_like(patches[:,:,2,0,0,None,None])
        patches[:,:,2] = random_depth_draw
        if self.is_initialized:
            s = torch.median(self.pg.patches_[self.n-3:self.n,:,2])
            patches[:,:,2] = s

        trace_record_index = None
        if self.trace_logger is not None:
            patch_center = self.P // 2
            trace_record_index = self.trace_logger.record_patch_frame(
                frame_id=int(self.counter),
                timestamp=float(tstamp),
                graph_n_before=int(self.n),
                initialized_before=bool(self.is_initialized),
                coords_feature=patches[0, :, :2, patch_center, patch_center],
                random_depth_draw=random_depth_draw[0, :, 0, 0],
                assigned_depth=patches[0, :, 2, patch_center, patch_center],
                feature_scale=float(self.RES),
            )

        self.pg.patches_[self.n] = patches

        ### update network attributes ###
        self.imap_[self.n % self.pmem] = imap.squeeze()
        self.gmap_[self.n % self.pmem] = gmap.squeeze()
        self.fmap1_[:, self.n % self.mem] = F.avg_pool2d(fmap[0], 1, 1)
        self.fmap2_[:, self.n % self.mem] = F.avg_pool2d(fmap[0], 4, 4)

        self.counter += 1
        motion_probe_value = None
        if self.n > 0 and not self.is_initialized:
            motion_probe_value = float(self.motion_probe())
            if motion_probe_value < 2.0:
                self.pg.delta[self.counter - 1] = (self.counter - 2, Id[0])
                if self.trace_logger is not None:
                    latest_pose = self.pg.poses_[self.n - 1] if self.n > 0 else None
                    self.trace_logger.mark_frame_result(
                        trace_record_index,
                        accepted=False,
                        motion_probe=motion_probe_value,
                        graph_n_after=int(self.n),
                        graph_m_after=int(self.m),
                        active_edges_after=int(self.pg.ii.numel()),
                        latest_pose=latest_pose,
                    )
                return

        self.n += 1
        self.m += self.M

        if self.cfg.LOOP_CLOSURE:
            if self.n - self.last_global_ba >= self.cfg.GLOBAL_OPT_FREQ:
                """ Add loop closure factors """
                lii, ljj = self.pg.edges_loop()
                if lii.numel() > 0:
                    self.last_global_ba = self.n
                    self.append_factors(lii, ljj)

        # Add forward and backward factors
        self.append_factors(*self.__edges_forw())
        self.append_factors(*self.__edges_back())

        if self.n == 8 and not self.is_initialized:
            self.is_initialized = True
            self._bootstrap_optimization_active = True
            try:
                for itr in range(12):
                    self.update()
            finally:
                self._bootstrap_optimization_active = False

        elif self.is_initialized:
            self.update()
            self.keyframe()

        if self.cfg.CLASSIC_LOOP_CLOSURE:
            self.long_term_lc.attempt_loop_closure(self.n)
            self.long_term_lc.lc_callback()

        if self.trace_logger is not None:
            latest_pose = self.pg.poses_[self.n - 1] if self.n > 0 else None
            self.trace_logger.mark_frame_result(
                trace_record_index,
                accepted=True,
                motion_probe=motion_probe_value,
                graph_n_after=int(self.n),
                graph_m_after=int(self.m),
                active_edges_after=int(self.pg.ii.numel()),
                latest_pose=latest_pose,
            )
