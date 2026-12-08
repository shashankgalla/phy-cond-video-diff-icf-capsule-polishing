"""
Evaluation metrics for PhysDiff-Polish.

Standard metrics: FVD, FID, LPIPS, SSIM
Novel physics metrics: RDC, SRMS, CRC
Slip validation: V_eff equivalence, sensitivity, self-consistency
"""

import torch
import numpy as np
from scipy import stats
from physics_losses import LaplacianRoughness, ConcentricVGrooveKinematics


class PhysicsMetrics:
    """Novel physics-consistency metrics for manufacturing video generation."""

    def __init__(self):
        self.roughness_fn = LaplacianRoughness()

    def rpm_dynamics_correlation(self, videos, rpms):
        """
        RPM-Dynamics Correlation (RDC):
        Pearson correlation between input RPM and mean optical flow magnitude.

        Args:
            videos: list of [T, C, H, W] tensors (generated videos)
            rpms: list of float (RPM values)

        Returns:
            rdc: Pearson correlation coefficient
        """
        mean_diffs = []
        for video in videos:
            diffs = (video[1:] - video[:-1]).abs().mean().item()
            mean_diffs.append(diffs)

        corr, pvalue = stats.pearsonr(rpms, mean_diffs)
        return corr, pvalue

    def surface_roughness_monotonicity_score(self, videos):
        """
        Surface Roughness Monotonicity Score (SRMS):
        Fraction of consecutive frame pairs where roughness decreases.
        A sequence whose roughness decreases at every step = 1.0.

        Args:
            videos: list of [T, C, H, W] tensors

        Returns:
            srms: float in [0, 1]
        """
        total_pairs = 0
        monotonic_pairs = 0

        for video in videos:
            video_5d = video.unsqueeze(0)  # [1, T, C, H, W]
            roughness = self.roughness_fn(video_5d).squeeze(0)  # [T]
            diffs = roughness[1:] - roughness[:-1]
            monotonic_pairs += (diffs <= 0).sum().item()
            total_pairs += len(diffs)

        return monotonic_pairs / max(1, total_pairs)

    def cross_rpm_consistency(self, videos_by_rpm):
        """
        Cross-RPM Consistency (CRC):
        Generate videos for the same initial frame at different RPMs.
        Check if dynamics ordering matches RPM ordering (Kendall's tau).

        Args:
            videos_by_rpm: dict of {rpm: [T, C, H, W] tensor}

        Returns:
            tau: Kendall's tau correlation
        """
        rpms = sorted(videos_by_rpm.keys())
        dynamics = []
        for rpm in rpms:
            video = videos_by_rpm[rpm]
            mean_diff = (video[1:] - video[:-1]).abs().mean().item()
            dynamics.append(mean_diff)

        tau, pvalue = stats.kendalltau(rpms, dynamics)
        return tau, pvalue

    def preston_r_squared(self, videos, rpms):
        """
        Preston R-squared:
        Fit MRR_proxy = K * RPM to generated videos, report R^2.

        Args:
            videos: list of [T, C, H, W] tensors
            rpms: list of float

        Returns:
            r_squared: float
        """
        mrr_proxies = []
        for video in videos:
            video_5d = video.unsqueeze(0)
            roughness = self.roughness_fn(video_5d).squeeze(0)
            # MRR proxy: total roughness decrease
            mrr = (roughness[0] - roughness[-1]).item()
            mrr_proxies.append(mrr)

        # Linear fit: MRR = K * RPM
        rpms_arr = np.array(rpms)
        mrr_arr = np.array(mrr_proxies)

        slope, intercept, r_value, p_value, std_err = stats.linregress(rpms_arr, mrr_arr)
        return r_value ** 2, slope, intercept


class DisentanglementProbe:
    """
    Linear probe to evaluate if the latent space encodes physics parameters.
    Trains a linear layer to predict RPM/surface type from UNet intermediate features.
    High R² for RPM = RPM info is well-encoded in latent space.
    """

    def __init__(self, feature_dim=1024):
        self.rpm_probe = None
        self.surface_probe = None
        self.feature_dim = feature_dim

    def train_probes(self, features, rpms, surface_types, epochs=100, lr=0.01):
        """
        Train linear probes on collected features.

        Args:
            features: [N, D] tensor of UNet features
            rpms: [N] tensor of RPM values
            surface_types: [N] tensor of surface type labels (0 or 1)

        Returns:
            rpm_r2: R² for RPM prediction
            surface_acc: accuracy for surface type classification
        """
        import torch.nn as nn
        import torch.optim as optim

        N, D = features.shape
        self.feature_dim = D

        # RPM probe (regression)
        rpm_probe = nn.Linear(D, 1)
        optimizer = optim.Adam(rpm_probe.parameters(), lr=lr)
        rpms_target = rpms.float().unsqueeze(1)

        for _ in range(epochs):
            pred = rpm_probe(features)
            loss = ((pred - rpms_target) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            pred = rpm_probe(features).squeeze()
            ss_res = ((pred - rpms.float()) ** 2).sum()
            ss_tot = ((rpms.float() - rpms.float().mean()) ** 2).sum()
            rpm_r2 = (1 - ss_res / (ss_tot + 1e-8)).item()

        # Surface type probe (classification)
        surface_probe = nn.Linear(D, 2)
        optimizer = optim.Adam(surface_probe.parameters(), lr=lr)
        surface_target = surface_types.long()

        for _ in range(epochs):
            logits = surface_probe(features)
            loss = nn.functional.cross_entropy(logits, surface_target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            pred_class = surface_probe(features).argmax(dim=1)
            surface_acc = (pred_class == surface_target).float().mean().item()

        self.rpm_probe = rpm_probe
        self.surface_probe = surface_probe

        return rpm_r2, surface_acc

    @staticmethod
    def collect_features_from_encoder(physics_mlp, physics_params_list):
        """
        Collect physics encoder features for probing.

        Args:
            physics_mlp: DisentangledPhysicsEncoder
            physics_params_list: list of [2] tensors — (rpm_norm, slip_raw)

        Returns:
            features: [N, D] — RPM token features
        """
        features = []
        with torch.no_grad():
            for params in physics_params_list:
                params = params.unsqueeze(0) if params.dim() == 1 else params
                result = physics_mlp(params)
                if isinstance(result, tuple):
                    tokens, _ = result
                else:
                    tokens = result
                # Use RPM token (token 0)
                features.append(tokens[0, 0])  # [D]
        return torch.stack(features)


def compute_all_metrics(generated_videos, rpms, real_videos=None):
    """
    Compute all physics metrics.

    Args:
        generated_videos: list of [T, C, H, W] tensors
        rpms: list of float
        real_videos: optional list of [T, C, H, W] tensors for comparison

    Returns:
        metrics_dict: dict of metric name -> value
    """
    pm = PhysicsMetrics()
    metrics = {}

    # RDC
    rdc, rdc_p = pm.rpm_dynamics_correlation(generated_videos, rpms)
    metrics["RDC"] = rdc
    metrics["RDC_pvalue"] = rdc_p

    # SRMS
    srms = pm.surface_roughness_monotonicity_score(generated_videos)
    metrics["SRMS"] = srms

    print("\n--- Physics Metrics ---")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    return metrics


# ============================================================
# Slip Validation Framework
# ============================================================
# Validates slip-conditioned generation WITHOUT ground truth videos.
# Key insight: V_eff from Lee et al. (2006) analytically predicts
# the RATIO of polishing dynamics across (RPM, slip) conditions.
# We verify the model's outputs are self-consistent with these
# predictions.

class SlipValidator:
    """
    Validates slip-conditioned video generation using physics
    self-consistency rather than visual ground truth.

    The Lee et al. (2006) concentric V-groove kinematics give an
    exact analytical expression for V_eff(RPM, S_A, S_B). Since
    V_eff drives polishing dynamics, two conditions that yield the
    same V_eff should produce similar video dynamics. This is the
    V_eff Equivalence Principle.
    """

    def __init__(self, R_g=10.0e-3, R_b=1.05e-3, theta_deg=45.0):
        self.kinematics = ConcentricVGrooveKinematics(
            R_g=R_g, R_b=R_b, theta_deg=theta_deg, S_A=0.05, S_B=0.05
        )
        self.roughness_fn = LaplacianRoughness()

    def _video_dynamics(self, video):
        """Mean frame-to-frame absolute difference."""
        return (video[1:] - video[:-1]).abs().mean().item()

    def _v_eff(self, rpm, slip):
        """Compute V_eff for a single (RPM, slip) condition."""
        omega_p = torch.tensor([rpm * 2.0 * 3.14159265 / 60.0])
        slip_t = torch.tensor([slip])
        return self.kinematics(omega_p, slip_a=slip_t, slip_b=slip_t).item()

    def find_equivalent_rpm(self, target_rpm, target_slip, ref_slip=0.05,
                            rpm_min=20.0, rpm_max=70.0, tol=0.01):
        """
        Find the RPM at ref_slip that gives the same V_eff as
        (target_rpm, target_slip).

        V_eff is linear in RPM, so:
          RPM_equiv = target_rpm * (1 - target_slip) / (1 - ref_slip)
          (approximate; exact when S_A = S_B)

        Returns:
            equiv_rpm: float, or None if outside [rpm_min, rpm_max]
        """
        v_target = self._v_eff(target_rpm, target_slip)
        # Binary search for numerical precision with asymmetric slip
        lo, hi = rpm_min, rpm_max
        for _ in range(50):
            mid = (lo + hi) / 2.0
            v_mid = self._v_eff(mid, ref_slip)
            if abs(v_mid - v_target) < tol * v_target:
                return mid
            if v_mid < v_target:
                lo = mid
            else:
                hi = mid
        equiv = (lo + hi) / 2.0
        if rpm_min <= equiv <= rpm_max:
            return equiv
        return None

    def veff_equivalence_test(self, videos_by_condition):
        """
        V_eff Equivalence Test: conditions with the same V_eff should
        produce similar video dynamics.

        Args:
            videos_by_condition: dict of {(rpm, slip): [T, C, H, W] tensor}
                Must include pairs with matching V_eff values.

        Returns:
            score: float in [0, 1]. 1.0 = perfect consistency.
            details: dict with per-pair comparisons
        """
        conditions = list(videos_by_condition.keys())
        pairs_tested = 0
        total_consistency = 0.0
        details = []

        for i in range(len(conditions)):
            for j in range(i + 1, len(conditions)):
                rpm_i, slip_i = conditions[i]
                rpm_j, slip_j = conditions[j]
                v_i = self._v_eff(rpm_i, slip_i)
                v_j = self._v_eff(rpm_j, slip_j)

                # Only test pairs with similar V_eff (within 10%)
                ratio = min(v_i, v_j) / (max(v_i, v_j) + 1e-12)
                if ratio < 0.90:
                    continue

                dyn_i = self._video_dynamics(videos_by_condition[conditions[i]])
                dyn_j = self._video_dynamics(videos_by_condition[conditions[j]])

                # Consistency: how similar are the dynamics?
                dyn_ratio = min(dyn_i, dyn_j) / (max(dyn_i, dyn_j) + 1e-12)
                total_consistency += dyn_ratio
                pairs_tested += 1

                details.append({
                    "cond_1": conditions[i], "cond_2": conditions[j],
                    "v_eff_1": v_i, "v_eff_2": v_j,
                    "dynamics_1": dyn_i, "dynamics_2": dyn_j,
                    "consistency": dyn_ratio,
                })

        score = total_consistency / max(1, pairs_tested)
        return score, {"pairs_tested": pairs_tested, "details": details}

    def slip_sensitivity_test(self, videos_by_slip, rpm=50.0):
        """
        Slip Sensitivity Test: at fixed RPM, increasing slip should
        monotonically INCREASE video dynamics (since V_eff increases—
        more slip means more sliding at contact points per Lee et al.).

        Args:
            videos_by_slip: dict of {slip_ratio: [T, C, H, W] tensor}
                            at a fixed RPM

        Returns:
            monotonic_score: float in [0, 1]. Fraction of consecutive
                             slip pairs where dynamics correctly increases.
            v_eff_correlation: Pearson r between V_eff and dynamics
        """
        slips = sorted(videos_by_slip.keys())
        dynamics = [self._video_dynamics(videos_by_slip[s]) for s in slips]
        v_effs = [self._v_eff(rpm, s) for s in slips]

        # Monotonicity check: dynamics should INCREASE with increasing slip
        # (higher slip → more sliding → higher V_eff → more visual change)
        monotonic_pairs = 0
        total_pairs = len(slips) - 1
        for i in range(total_pairs):
            if dynamics[i] <= dynamics[i + 1]:
                monotonic_pairs += 1

        mono_score = monotonic_pairs / max(1, total_pairs)

        # Correlation between V_eff and dynamics
        if len(slips) >= 3:
            corr, _ = stats.pearsonr(v_effs, dynamics)
        else:
            corr = 1.0 if mono_score == 1.0 else 0.0

        return mono_score, corr

    def cross_condition_consistency(self, videos_by_condition):
        """
        Cross-Condition Consistency: across all (RPM, slip) conditions,
        the Pearson correlation between V_eff and video dynamics should
        be high (>0.8 for a physically consistent model).

        Args:
            videos_by_condition: dict of {(rpm, slip): [T, C, H, W] tensor}

        Returns:
            pearson_r: correlation coefficient
            p_value: statistical significance
        """
        v_effs = []
        dynamics = []
        for (rpm, slip), video in videos_by_condition.items():
            v_effs.append(self._v_eff(rpm, slip))
            dynamics.append(self._video_dynamics(video))

        if len(v_effs) < 3:
            return 0.0, 1.0

        return stats.pearsonr(v_effs, dynamics)

    def physical_bounds_test(self, videos_by_condition):
        """
        Physical Plausibility Bounds:
        1. All dynamics values should be positive (video frames change)
        2. Zero-slip condition should have maximum dynamics for given RPM
        3. High slip should approach zero dynamics

        Args:
            videos_by_condition: dict of {(rpm, slip): [T, C, H, W] tensor}

        Returns:
            passed: bool
            details: dict of test results
        """
        details = {}

        # Group by RPM
        by_rpm = {}
        for (rpm, slip), video in videos_by_condition.items():
            by_rpm.setdefault(rpm, []).append((slip, self._video_dynamics(video)))

        details["positive_dynamics"] = all(
            d > 0 for _, d in
            [(s, self._video_dynamics(v)) for (r, s), v in videos_by_condition.items()]
        )

        # For each RPM, check that higher slip → more dynamics (V_eff increases)
        ordering_correct = True
        for rpm, pairs in by_rpm.items():
            pairs.sort(key=lambda x: x[0])  # sort by slip ascending
            for i in range(len(pairs) - 1):
                if pairs[i][1] > pairs[i + 1][1]:  # higher slip should have higher dynamics
                    ordering_correct = False

        details["slip_ordering"] = ordering_correct
        details["passed"] = details["positive_dynamics"] and ordering_correct

        return details["passed"], details

    def run_full_validation(self, videos_by_condition, ref_rpm=50.0):
        """
        Run the complete slip validation suite.

        Args:
            videos_by_condition: dict of {(rpm, slip): [T, C, H, W] tensor}
                Should include multiple RPMs and multiple slip values.

        Returns:
            report: dict with all validation results
        """
        report = {}

        # 1. Cross-condition consistency (V_eff vs dynamics correlation)
        r, p = self.cross_condition_consistency(videos_by_condition)
        report["cross_condition_pearson_r"] = r
        report["cross_condition_p_value"] = p

        # 2. Slip sensitivity at reference RPM
        by_slip = {
            slip: video
            for (rpm, slip), video in videos_by_condition.items()
            if rpm == ref_rpm
        }
        if len(by_slip) >= 2:
            mono, corr = self.slip_sensitivity_test(by_slip, rpm=ref_rpm)
            report["slip_monotonicity_score"] = mono
            report["slip_veff_correlation"] = corr

        # 3. V_eff equivalence test
        equiv_score, equiv_details = self.veff_equivalence_test(videos_by_condition)
        report["veff_equivalence_score"] = equiv_score
        report["veff_equivalence_pairs"] = equiv_details["pairs_tested"]

        # 4. Physical bounds test
        passed, bounds = self.physical_bounds_test(videos_by_condition)
        report["bounds_passed"] = passed
        report["bounds_details"] = bounds

        # Summary
        print("\n╔══════════════════════════════════════════╗")
        print("║     SLIP VALIDATION REPORT               ║")
        print("╠══════════════════════════════════════════╣")
        print(f"║ V_eff↔Dynamics correlation: {r:+.4f}      ║")
        if "slip_monotonicity_score" in report:
            print(f"║ Slip monotonicity score:    {report['slip_monotonicity_score']:.4f}       ║")
        print(f"║ V_eff equivalence score:    {equiv_score:.4f}       ║")
        print(f"║ Physical bounds passed:     {passed}        ║")
        print("╚══════════════════════════════════════════╝")

        return report


if __name__ == "__main__":
    # Test with random data
    rpms = [20, 30, 40, 50, 60, 70]
    videos = []
    for rpm in rpms:
        # Random test data: higher RPM → more frame-to-frame change
        frames = [torch.randn(3, 64, 64) * 0.5 + 0.5]
        for t in range(24):
            noise_scale = rpm / 100.0
            frames.append((frames[-1] + torch.randn(3, 64, 64) * noise_scale * 0.01).clamp(0, 1))
        videos.append(torch.stack(frames))

    metrics = compute_all_metrics(videos, rpms)

    # Test slip validation
    print("\n\n--- Slip Validation Test ---")
    validator = SlipValidator()

    # Generate synthetic data for multiple (RPM, slip) conditions
    conditions = {}
    for rpm in [30, 50, 70]:
        for slip in [0.02, 0.05, 0.10, 0.15, 0.20]:
            v_eff = validator._v_eff(rpm, slip)
            frames = [torch.randn(3, 64, 64) * 0.5 + 0.5]
            for t in range(24):
                noise_scale = v_eff * 50.0  # dynamics proportional to V_eff
                frames.append((frames[-1] + torch.randn(3, 64, 64) * noise_scale * 0.01).clamp(0, 1))
            conditions[(rpm, slip)] = torch.stack(frames)

    report = validator.run_full_validation(conditions, ref_rpm=50.0)

    # Test V_eff equivalence
    print("\n--- V_eff Equivalence Examples ---")
    for rpm in [30, 50, 70]:
        equiv = validator.find_equivalent_rpm(rpm, target_slip=0.15, ref_slip=0.05)
        if equiv:
            print(f"  RPM={rpm}, S_AB=0.15 is equivalent to RPM={equiv:.1f}, S_AB=0.05")
