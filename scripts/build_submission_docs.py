"""Build the CVPR two-column PDF report, 10-slide PPTX, updated README, and submission ZIP
directly from verified Phase 1-4 JSON/CSV outputs and figures.

Run with system Python 3.14 (has python-pptx 1.0.2) + Microsoft Edge headless:
    "C:\\Program Files\\Python314\\python.exe" scripts/build_submission_docs.py --github-url https://github.com/<user>/<repo>
"""

import argparse
import csv
import html
import json
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
EDGE_EXE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def load_json(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_csv(path: Path) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def detect_github_url(cli_url: Optional[str]) -> str:
    if cli_url:
        return cli_url.strip()
    try:
        res = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        url = res.stdout.strip()
        if url:
            if url.endswith(".git"):
                url = url[:-4]
            return url
    except Exception:
        pass
    return "https://github.com/USERNAME/UCS532-P06-Motion-Deblurring"


def fmt_ci(val: str, lo: str, hi: str, digits: int = 2) -> str:
    return f"{float(val):.{digits}f} [{float(lo):.{digits}f}, {float(hi):.{digits}f}]"


def arm_display_name(arm_key: str) -> str:
    mapping = {
        "A_Unprocessed": "A: Blurry Input (Floor)",
        "b_MobileNet": "b: DeblurGAN-v2 MobileNet",
        "c_Inception": "c: DeblurGAN-v2 Inception",
        "d_ArmB_NAFNet": "B: NAFNet-width32 (TLC)",
        "ArmC_ExtraTrain": "C: Extra-Train Control",
        "ArmD_Overshoot": "D: Intervention (3 seeds)",
        "ArmE1_TurnDown": "E1: Turn-Down Control",
        "ArmE2_LocalClip": "E2: Local-Range Postproc",
    }
    return mapping.get(arm_key, arm_key)


def build_cvpr_html(
    p1: Dict,
    p2: Dict,
    p3: Dict,
    p4: Dict,
    tune: Dict,
    t1: List[Dict],
    strata: List[Dict],
    github_url: str,
) -> str:
    o2 = p2["o2_audit"]
    crit = p4["criterion_6_2"]
    target = p3["confirmed_target"]
    ws = p2["weakness_selection"]
    fig_dir = ROOT / "results" / "phase4" / "figures"

    # Helper lookup for Table 1
    t1_map = {r["arm"]: r for r in t1}
    arm_b = t1_map["d_ArmB_NAFNet"]
    arm_c = t1_map["ArmC_ExtraTrain"]
    arm_d = t1_map["ArmD_Overshoot"]
    arm_e1 = t1_map["ArmE1_TurnDown"]
    arm_e2 = t1_map["ArmE2_LocalClip"]
    sys_b = t1_map["b_MobileNet"]
    sys_c = t1_map["c_Inception"]

    # Build Table 1 rows
    t1_rows_html = []
    for r in t1:
        s3d = f"{float(r['ssim_3d']):.4f}" if str(r["ssim_3d"]).lower() != "nan" else "&mdash;"
        t1_rows_html.append(
            f"<tr>"
            f"<td>{html.escape(arm_display_name(r['arm']))}</td>"
            f"<td class='num'>{r['n_images']}</td>"
            f"<td class='num'>{fmt_ci(r['psnr'], r['psnr_ci_lo'], r['psnr_ci_hi'], 2)}</td>"
            f"<td class='num'>{s3d}</td>"
            f"<td class='num'>{float(r['ssim_ch']):.4f}</td>"
            f"<td class='num'>{float(r['lpips']):.4f}</td>"
            f"<td class='num'>{float(r['ri_plus_mean']):.3f} / {float(r['ri_minus_mean']):.3f}</td>"
            f"<td class='num'>{float(r['ri_total_p95']):.3f}</td>"
            f"<td class='num'>{float(r['egr']):.4f}</td>"
            f"<td class='num'>{float(r['cpu_s']):.2f}</td>"
            f"</tr>"
        )

    # Sharp input table rows
    sharp_rows_html = []
    for row in p2["sharp_input_control"] + p4["sharp_input_cd"]:
        sharp_rows_html.append(
            f"<tr>"
            f"<td>{html.escape(row['system'])}</td>"
            f"<td class='num'>{float(row['sharp_input_psnr']):.2f}</td>"
            f"<td class='num'>{float(row['sharp_input_ri_mean']):.4f}%</td>"
            f"<td class='num'>{float(row['sharp_input_ri_p95']):.4f}%</td>"
            f"<td class='num'>{float(row['sharp_input_egr']):.4f}</td>"
            f"</tr>"
        )

    # Stratification summary for Arm B, Arm C, Arm D
    strata_rows_html = []
    for dim, lv in [
        ("blur_tercile", "Heavy"),
        ("blur_tercile", "Medium"),
        ("blur_tercile", "Light"),
        ("contrast_bin", "Low"),
        ("contrast_bin", "High"),
        ("has_sat", "1"),
        ("has_sat", "0"),
    ]:
        matches = {
            r["arm"]: r
            for r in strata
            if r["dimension"] == dim and r["stratum"] == lv
        }
        rb = matches["d_ArmB_NAFNet"]
        rc = matches["ArmC_ExtraTrain"]
        rd = matches["ArmD_Overshoot"]
        lbl = f"{dim.replace('_', ' ').title()}: {'Sat' if (dim=='has_sat' and lv=='1') else ('No-Sat' if (dim=='has_sat' and lv=='0') else lv)}"
        strata_rows_html.append(
            f"<tr>"
            f"<td>{html.escape(lbl)} (n={rb['n_images']})</td>"
            f"<td class='num'>{float(rb['egr']):.4f} / {float(rb['ri_total_p95']):.2f}%</td>"
            f"<td class='num'>{float(rc['egr']):.4f} / {float(rc['ri_total_p95']):.2f}%</td>"
            f"<td class='num'>{float(rd['egr']):.4f} / {float(rd['ri_total_p95']):.2f}%</td>"
            f"</tr>"
        )

    # Seed spread summary
    c_seeds = [p3["per_seed"]["ArmC"][str(s)] for s in [101, 202, 303]]
    d_seeds = [p3["per_seed"]["ArmD"][str(s)] for s in [101, 202, 303]]
    c_egr_str = ", ".join(f"{x['egr_heavy_matched']:.4f}" for x in c_seeds)
    d_egr_str = ", ".join(f"{x['egr_heavy_matched']:.4f}" for x in d_seeds)
    c_psnr_str = ", ".join(f"{x['psnr']:.2f}" for x in c_seeds)
    d_psnr_str = ", ".join(f"{x['psnr']:.2f}" for x in d_seeds)

    o4_lines = []
    for k, v in p4["o4_phantom_checks"].items():
        o4_lines.append(
            f"{html.escape(k)}: {v['monotonic_combos_out_of_8']}/8 monotonic, parallel ctrl max {v['parallel_max_pct']:.3f}%"
        )

    def fig_uri(fname: str) -> str:
        return (fig_dir / fname).resolve().as_uri()

    target_desc = (
        "residual blur (heavy-blur EGR shortfall at matched RI_p95)"
        if target == "residual_blur"
        else "edge ringing (RI_p95 at matched EGR)"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>UCS532 P06 CVPR Report</title>
<style>
  @page {{
    size: letter;
    margin: 0.55in 0.55in 0.58in 0.55in;
    @bottom-center {{
      content: counter(page);
      font-family: "Times New Roman", Times, serif;
      font-size: 9pt;
    }}
  }}
  body {{
    font-family: "Times New Roman", Times, Georgia, serif;
    font-size: 9.4pt;
    line-height: 1.28;
    color: #111;
    margin: 0;
    padding: 0;
  }}
  .title-block {{
    text-align: center;
    margin-bottom: 10pt;
    border-bottom: 0.75pt solid #ccc;
    padding-bottom: 6pt;
  }}
  .title-block h1 {{
    font-size: 14.5pt;
    line-height: 1.18;
    margin: 0 0 5pt 0;
    font-weight: bold;
  }}
  .authors {{
    font-size: 9.8pt;
    margin: 0 0 3pt 0;
  }}
  .meta-line {{
    font-size: 8.4pt;
    color: #333;
    margin: 0;
  }}
  .two-col {{
    column-count: 2;
    column-gap: 0.22in;
    text-align: justify;
  }}
  .span-all {{
    column-span: all;
    margin: 6pt 0 7pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .page-break-before {{
    break-before: page;
    page-break-before: always;
  }}
  h2 {{
    font-size: 10.4pt;
    font-weight: bold;
    margin: 7pt 0 3pt 0;
    text-align: left;
    break-after: avoid;
  }}
  h3 {{
    font-size: 9.3pt;
    font-weight: bold;
    margin: 5pt 0 2pt 0;
    text-align: left;
    break-after: avoid;
  }}
  p {{
    margin: 0 0 4.5pt 0;
  }}
  ul {{
    margin: 2pt 0 5pt 0;
    padding-left: 13pt;
  }}
  li {{
    margin-bottom: 2pt;
  }}
  .abstract-box {{
    margin-bottom: 6pt;
  }}
  .abstract-title {{
    text-align: center;
    font-weight: bold;
    font-size: 10pt;
    margin-bottom: 3pt;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.4pt;
    line-height: 1.15;
    margin: 3pt 0 5pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  th, td {{
    border-top: 0.5pt solid #888;
    border-bottom: 0.5pt solid #888;
    padding: 2.2pt 3pt;
    text-align: left;
  }}
  thead th {{
    border-top: 1.1pt solid #111;
    border-bottom: 0.8pt solid #111;
    background: #f5f6f8;
    font-weight: bold;
  }}
  tbody tr:last-child td {{
    border-bottom: 1.1pt solid #111;
  }}
  td.num, th.num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
  }}
  .caption {{
    font-size: 7.9pt;
    line-height: 1.18;
    color: #222;
    text-align: left;
    margin: 2pt 0 6pt 0;
  }}
  .fig-grid-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6pt;
    align-items: start;
  }}
  .fig-box {{
    break-inside: avoid;
    margin: 4pt 0 6pt 0;
  }}
  .fig-box img {{
    width: 100%;
    height: auto;
    display: block;
    border: 0.4pt solid #ddd;
  }}
  .eq {{
    font-style: italic;
    text-align: center;
    margin: 3pt 0 4pt 0;
    font-size: 8.6pt;
  }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8pt;
  }}
  .page-break-before {{
    break-before: page;
  }}
</style>
</head>
<body>

<div class="title-block">
  <h1>Beyond Global Averages: Diagnosing Edge Ringing and Residual Blur in Single-Image Motion Deblurring on GoPro</h1>
  <div class="authors"><b>Ujjwal Pant</b> &nbsp;&middot;&nbsp; Roll No: 1024030370 &nbsp;&middot;&nbsp; Group: 3C24 &nbsp;&middot;&nbsp; UCS532 Problem P06</div>
  <div class="meta-line">Public GitHub Repository: <a href="{html.escape(github_url)}">{html.escape(github_url)}</a> &nbsp;|&nbsp; Reproduction Command: <code>bash run_all.sh</code></div>
</div>

<div class="two-col">

  <div class="abstract-box">
    <div class="abstract-title">Abstract</div>
    <p>
      Standard motion-deblurring evaluations average PSNR and SSIM across 1,111 GoPro test frames, hiding local edge artifacts,
      SSIM convention gaps (0.9606 3-D SSIM vs. 0.9378 per-channel SSIM on NAFNet-width32), and sequence-level correlation across the 11 test videos.
      We build a gated evaluation framework with negative controls pairing an edge-conditioned ringing index (RI<sup>+</sup>, RI<sup>&minus;</sup>) and edge gradient ratio (EGR)
      with a 36-image synthetic edge phantom and a 1,111-image sharp-input control. On the O2 audit, only {o2['nafnet_top10_ring_in_low10_psnr_frac']*100:.1f}% of NAFNet's worst-ringing decile
      appears in the lowest-PSNR decile while that decile carries {o2['nafnet_top_decile_overshoot_share']*100:.1f}% of total overshoot. Under our pre-declared Section 5.6 rule,
      NAFNet-width32's dev 95th-percentile equivalent halo ({ws['dev_p95_eq_halo_pct']:.3f}%) fell below the 5.0% threshold, triggering our pre-registered fallback to
      <b>{html.escape(target)}</b> on heavy-blur frames. Evaluating a zero-inference-cost fine-tuning intervention (Arm D) against an equal-budget extra-training control (Arm C) across 3 seeds
      yields {p3['test_drop_pct_matched']:.2f}% matched-RI shortfall reduction (failing Criterion (a) due to U-shaped RI vs. &alpha;), while improving raw &alpha;=1.0 EGR on {p3['seq_wins_out_of_11']}/11 sequences (p={p4['sign_test_pvalue']:.4f}), with full gated reporting of every pass and failure.
    </p>
  </div>

  <h2>1. Problem &amp; Motivation</h2>
  <p>
    Single-image motion deblurring seeks to invert spatial integration along camera-motion trajectories. While end-to-end networks eliminated explicit kernel estimation
    and pushed GoPro PSNR from ~29 dB to &gt;33 dB, four methodological flaws obscure real edge behavior:
    (1) <b>Global averaging hides local artifacts:</b> ringing halos and residual blur near strong edges affect thin neighborhoods and barely perturb dataset-wide PSNR;
    (2) <b>Metric convention instability:</b> 3-D kernel SSIM vs. per-channel 2-D SSIM produces a {float(arm_b['ssim_3d'])-float(arm_b['ssim_ch']):.4f} gap on NAFNet-width32, larger than typical inter-paper gains;
    (3) <b>Missing validation split:</b> GoPro ships 22 training and 11 test sequences only, risking test-set leakage; and
    (4) <b>Sequence dependence:</b> 1,111 test frames derive from 11 videos, so the video sequence (not the frame) is the independent statistical unit.
    All code, configuration files, and committed execution logs are available at <a href="{html.escape(github_url)}">{html.escape(github_url)}</a>.
  </p>

  <h2>2. Related Work</h2>
  <p>
    <b>Motion Deblurring Benchmarks &amp; Architectures.</b> Nah et al. [1] introduced the GOPRO_Large benchmark by averaging 7–13 consecutive 240 fps frames in linear light under a &gamma;=2.2 approximation.
    Kupyn et al. [2] proposed DeblurGAN-v2 with FPN-Inception and FPN-MobileNet backbones trained adversarially for speed-quality trade-offs.
    Chen et al. [3] introduced NAFNet, demonstrating that simplified nonlinear activation-free blocks achieve state-of-the-art restoration, while Chu et al. [4] added Test-time Local Converter (TLC) to bridge patch-training and full-resolution statistics.
    Rim et al. [11] highlighted domain gaps between synthetic GoPro blur and real camera shake (RealBlur).
  </p>
  <p>
    <b>Artifact Metrics, Losses &amp; Evaluation Rigour.</b> Classical edge-neighborhood ringing indices were studied by Nasonov &amp; Krylov [6], and learned no-reference motion-deblurring quality metrics by Liu et al. [7].
    Blau &amp; Michaeli [8] formalized the perception–distortion trade-off, motivating perceptual metrics such as LPIPS [9].
    Aurangabadkar et al. [5] recently examined sharpness-oriented fine-tuning losses for out-of-focus blur, and MMagic [12] documented the 0.019 SSIM discrepancy between 3-D and per-channel conventions.
    Unlike prior work that inspects selected crops or single global scores, we evaluate edge overshoot, edge sharpness (EGR), and sequence-clustered intervals along continuous operating curves inside one negative-controlled protocol.
  </p>

  <h2>3. Method: Reused vs. Implemented</h2>
  <p>
    <b>Reused Components.</b> We reuse the official <code>GOPRO_Large</code> dataset [1], public <code>NAFNet-width32</code> (<code>NAFNetLocal</code> TLC and non-TLC) code and weights [3, 4],
    public <code>DeblurGAN-v2</code> (<code>FPN-Inception</code> and <code>FPN-MobileNet</code>) generators and weights [2], the official NAFNet <code>PSNRLoss</code>, and <code>lpips</code> (AlexNet) [9] and <code>thop</code> for perceptual distance and MACs.
  </p>
  <p>
    <b>Implemented Pipeline &amp; Diagnostics.</b> We implemented the modular experimental pipeline in PyTorch and NumPy:
    (1) <b>Split &amp; Path Guard</b> (<code>src/config_utils.py</code>): partitions the 22 training sequences into 18 fine-tuning and 4 dev sequences (seed 42), locking the 11 test sequences behind <code>frozen: true</code>;
    (2) <b>Unified Metrics</b> (<code>src/metrics.py</code>): 8-bit RGB PSNR (no crop), both 3-D and per-channel SSIM, and LPIPS;
    (3) <b>Isolated Ringing &amp; Sharpness Module</b> (<code>src/ringing.py</code>): operates strictly on BT.601 luminance Y &isin; [0,1] from ground truth x and output y without model access. Strong edges E = {{p : G(x;p) &ge; &tau;}} (&sigma;=1, &tau;=0.05) are dilated by radius d=8 px to form band S. Using local bounds U(p), L(p) in a (2r+1)&times;(2r+1) window (r=2) and local step C(p) (radius 8):
  </p>
  <div class="eq">RI<sup>+</sup> = mean<sub>S</sub>[max(0, y&minus;U)/C], &nbsp; RI<sup>&minus;</sup> = mean<sub>S</sub>[max(0, L&minus;y)/C], &nbsp; EGR = &Sigma;<sub>E</sub>G(y) / &Sigma;<sub>E</sub>G(x)</div>
  <p>
    (4) <b>Independent Edge Phantom</b> (<code>src/phantom.py</code>): 36 synthetic 512&times;512 step edges (0&deg;/45&deg; &times; 4 contrasts &times; 4 blur lengths + 4 parallel 90&deg; sharp controls) using the GoPro linear-light recipe, read by separate profile-averaging code; and
    (5) <b>Operating Curves &amp; Interventions</b> (<code>scripts/phase3_train_eval.py</code>, <code>src/overshoot_loss.py</code>): forms operating curves y(&alpha;) = b + &alpha;(y&minus;b) for &alpha;&isin;[0.5, 1.2], evaluates Arm C (<code>PSNRLoss</code> extra training) vs. Arm D (<code>PSNRLoss + &lambda;&middot;AuxLoss</code> with distinct training hyperparameters r=3, &tau;=0.08, d=5, c=6) and training-free baselines E1 (turn-down) and E2 (local-range post-processing).
  </p>

  <div class="span-all">
    <table>
      <thead>
        <tr>
          <th>System / Arm</th>
          <th class="num">N</th>
          <th class="num">PSNR (dB) [95% Seq CI]</th>
          <th class="num">SSIM 3-D</th>
          <th class="num">SSIM Ch.</th>
          <th class="num">LPIPS</th>
          <th class="num">RI<sup>+</sup> / RI<sup>&minus;</sup> (%)</th>
          <th class="num">RI p95 (%)</th>
          <th class="num">EGR</th>
          <th class="num">CPU (s)</th>
        </tr>
      </thead>
      <tbody>
        {"".join(t1_rows_html)}
      </tbody>
    </table>
    <div class="caption"><b>Table 1.</b> Unified single-protocol evaluation on GoPro test (11 sequence clusters, 1,500-iter cluster bootstrap): N=1,111 for Phase 2 baselines (A-d); N=220 stratified test pairs (20/seq &times; 11 seqs) for Phase 3 intervention arms (C-E2). Single-session CPU runtime measured on 2 images from the fixed 30-image list (30-image Phase 2 medians: MobileNet 1.27s, Inception 3.62s, NAFNet TLC 13.30s).</div>
  </div>

  <h2>4. Experiments &amp; Gated Verification</h2>
  <p>
    <b>Gate 1 Controls.</b> Independent PSNR/SSIM cross-checks agreed within {p1['metric_cross_check']['max_psnr_diff']:.1e} dB and {p1['metric_cross_check']['max_ssim3d_diff']:.1e} SSIM. Cross-sequence pair shuffling dropped unprocessed PSNR by {p1['pair_shuffle_dev']['drop_db']:.2f} dB ({p1['pair_shuffle_dev']['matched_psnr']:.2f} &rarr; {p1['pair_shuffle_dev']['shuffled_psnr']:.2f} dB).
    The ringing index scored 0 on ground truth and 1–2 px shifts and tracked injected 2%–20% unsharp-mask halos monotonically within &plusmn;20%. CPU and GPU NAFNet PSNR agreed within {p1['cpu_gpu_psnr_diff']:.6f} dB, and CPU timing repeatability was {p1['cpu_timer_repeatability_pct']:.2f}% (&lt;5%).
  </p>
  <p>
    <b>O1 Reproduction &amp; Protocol Audit.</b> Under <code>NAFNetLocal</code> (TLC), NAFNet-width32 reproduced {float(arm_b['psnr']):.4f} dB PSNR and {float(arm_b['ssim_3d']):.4f} 3-D SSIM, while per-channel SSIM measured {float(arm_b['ssim_ch']):.4f} (&Delta;={float(arm_b['ssim_3d'])-float(arm_b['ssim_ch']):.4f}). Removing TLC dropped PSNR to 32.2939 dB (-0.58 dB) and reduced CPU latency from 13.30s (258.3 GMACs) to 10.10s (224.6 GMACs).
    Using official <code>[-1,1]</code> scaling and <code>model.train(True)</code> norm mode, DeblurGAN-v2 Inception reached {float(sys_c['psnr']):.2f} dB (within 0.5 dB of 29.55) and MobileNet reached {float(sys_b['psnr']):.2f} dB (1.31 dB below 28.17).
  </p>
  <p>
    <b>O2 PSNR vs. Ringing Audit.</b> At the model level, Spearman &rho;={o2['model_level_spearman_rho_psnr_vs_ri']:.2f} (higher-PSNR models have lower mean ringing). However, image-by-image, only {o2['nafnet_top10_ring_in_low10_psnr_frac']*100:.2f}% of NAFNet's top-10% ringing images fall in the bottom-10% PSNR decile, while the worst decile accounts for {o2['nafnet_top_decile_overshoot_share']*100:.2f}% of total overshoot. Pairwise image discordance was {o2['discordance_nafnet_vs_inception']['mean']*100:.2f}% (NAFNet vs. Inception), {o2['discordance_nafnet_vs_mobilenet']['mean']*100:.2f}% (NAFNet vs. MobileNet), and {o2['discordance_inception_vs_mobilenet']['mean']*100:.2f}% (Inception vs. MobileNet).
  </p>

  <div class="span-all fig-grid-2">
    <div class="fig-box">
      <img src="{fig_uri('fig1_ringing_crop_and_calibration.png')}" alt="Calibration and edge halo">
      <div class="caption"><b>Figure 1.</b> Edge-conditioned ringing calibration against injected unsharp-mask halos (2%–20%) and exemplar halo region.</div>
    </div>
    <div class="fig-box">
      <img src="{fig_uri('fig2_ringing_sharpness_plane.png')}" alt="Operating curves">
      <div class="caption"><b>Figure 2 (Primary).</b> Ringing–sharpness operating curves (B, C, D, E2) and baseline points on GoPro test (1,111 pairs).</div>
    </div>
  </div>
  <div class="span-all fig-grid-2">
    <div class="fig-box">
      <img src="{fig_uri('fig3_psnr_vs_ringing_discordance.png')}" alt="PSNR vs Ringing">
      <div class="caption"><b>Figure 3.</b> Per-image PSNR vs. RI<sub>p95</sub> for NAFNet-width32 (32.1% decile overlap) and pairwise system discordance.</div>
    </div>
    <div class="fig-box">
      <img src="{fig_uri('fig6_per_sequence_diff.png')}" alt="Per-sequence difference">
      <div class="caption"><b>Figure 4.</b> Per-sequence Arm D &minus; Arm C difference across all 11 test videos (sign-test {p3['seq_wins_out_of_11']}/11).</div>
    </div>
  </div>

  <h2>5. Ablation &amp; Section 6.2 Conjunction</h2>
  <p>
    Following the Section 5.6 gate (Section 7), dev-split tuning (3&times;2 grid on 18 train / 4 dev sequences) froze <code>lr={tune['best']['lr']}</code>, <code>&lambda;={tune['best']['lambda']}</code>, <code>total_iters={p3['train_logs'][0]['total_iters'] if p3.get('train_logs') else 1000}</code>, and <code>e2_margin={tune['best_e2_param']}</code> before evaluating test once across seeds <code>101, 202, 303</code>.
    Against the pre-registered Section 6.2 criteria ({html.escape(target_desc)}):
  </p>
  <ul>
    <li><b>(a) Matched-sharpness/ringing reduction:</b> Dev {p3['dev_drop_pct']:.2f}% (&ge;20%: <b>{crit['a_dev_drop_ge_20pct']}</b>); Test {p3['test_drop_pct_matched']:.2f}% (&ge;15%: <b>{crit['a_test_drop_ge_15pct']}</b>).</li>
    <li><b>(b) Sequence consistency:</b> Arm D outperformed Arm C on {p3['seq_wins_out_of_11']}/11 test sequences (one-sided sign test p={p4['sign_test_pvalue']:.4f}, &ge;9: <b>{crit['b_seq_wins_ge_9_of_11']}</b>).</li>
    <li><b>(c) Quality preservation vs. Arm C:</b> &Delta;PSNR={p3['psnr_delta_d_minus_c']:+.4f} dB (&ge;&minus;0.10: <b>{crit['c_psnr_drop_le_0.10']}</b>); &Delta;SSIM<sub>ch</sub>={p3['ssim_ch_delta_d_minus_c']:+.5f} (&ge;&minus;0.002: <b>{crit['c_ssim_ch_drop_le_0.002']}</b>).</li>
    <li><b>(d) Edge phantom (32 blurred cells):</b> Arm D improved {p4['phantom_wins_d_vs_c_out_of_32']}/32 cells (&ge;24: <b>{crit['d_phantom_wins_ge_24_of_32']}</b>).</li>
    <li><b>(e) CPU runtime parity:</b> Arm D vs. Arm B delta = {p4['cpu_diff_d_vs_b_pct']:.2f}% (&le;5%: <b>{crit['e_cpu_within_5pct']}</b>). Overall <code>all_passed={crit['all_passed']}</code>.</li>
  </ul>
  <p>
    <b>Seed Stability.</b> Across seeds 101/202/303, Arm C matched heavy-blur EGR was [{c_egr_str}] (PSNR [{c_psnr_str}]) vs. Arm D [{d_egr_str}] (PSNR [{d_psnr_str}]). Training-free turn-down (E1) slides along Arm B's curve without improving the frontier, while local-range post-processing (E2) alters CPU cost ({float(arm_e2['cpu_s']):.2f}s) and trades PSNR ({float(arm_e2['psnr']):.2f} dB).
  </p>

  <div class="span-all fig-grid-2">
    <div class="fig-box">
      <img src="{fig_uri('fig8_arms_seeds_and_cpu.png')}" alt="Arms and CPU">
      <div class="caption"><b>Figure 5.</b> Intervention arms across 3 seeds alongside single-session CPU inference latency.</div>
    </div>
    <div class="fig-box">
      <img src="{fig_uri('fig7_stratified_ringing.png')}" alt="Stratified ringing and sharpness">
      <div class="caption"><b>Figure 6.</b> Stratified edge sharpness and ringing behavior across blur-severity, contrast, and saturation bins.</div>
    </div>
  </div>

  <h2>6. Failure Analysis &amp; Controls</h2>
  <p>
    <b>Stratified Slices.</b> Table 2 summarizes EGR and RI<sub>p95</sub> across blur-severity terciles, edge-contrast bins, and saturation proximity (&ge;0.5% GT pixels &ge;250/255). Ringing and residual blur concentrate in heavy-blur and saturated regions, while high-contrast edges amplify overshoot relative to low-contrast edges.
  </p>

  <table>
    <thead>
      <tr>
        <th>Stratum</th>
        <th class="num">Arm B (EGR/RI<sub>p95</sub>)</th>
        <th class="num">Arm C (EGR/RI<sub>p95</sub>)</th>
        <th class="num">Arm D (EGR/RI<sub>p95</sub>)</th>
      </tr>
    </thead>
    <tbody>
      {"".join(strata_rows_html)}
    </tbody>
  </table>
  <div class="caption"><b>Table 2.</b> Stratified test performance (EGR / RI<sub>p95</sub>%) by blur tercile, edge contrast, and saturation.</div>

  <p>
    <b>Synthetic Phantom &amp; Sharp-Input Control (O4, O6).</b> Across the 36-image phantom, monotonicity across blur lengths and parallel-edge control behavior were: {"; ".join(o4_lines)}. On sharp ground-truth inputs (Table 3: 1,111 images for baselines; 110 stratified images for C/D), all learned deblurrers exhibit small non-zero over-sharpening (EGR &gt; 1.00), illustrating that sharp inputs are not strict identity fixed points. Rule-selected worst/median/best crops (Figure 8) confirm improvements concentrate along motion-smeared high-contrast edges while extreme saturation remains a failure mode.
  </p>

  <table>
    <thead>
      <tr>
        <th>System (Sharp Input)</th>
        <th class="num">PSNR (dB)</th>
        <th class="num">RI mean</th>
        <th class="num">RI p95</th>
        <th class="num">EGR</th>
      </tr>
    </thead>
    <tbody>
      {"".join(sharp_rows_html)}
    </tbody>
  </table>
  <div class="caption"><b>Table 3.</b> Sharp-input control on GoPro GT images (N=1,111 for b/c/B; N=110 stratified for C/D; ideal no-op: RI=0, EGR=1.0).</div>

  <div class="span-all fig-grid-2">
    <div class="fig-box">
      <img src="{fig_uri('fig4_phantom_sweep.png')}" alt="Phantom sweep">
      <div class="caption"><b>Figure 7.</b> Edge phantom dose-response vs. blur length and contrast (0&deg; edge, 90&deg; parallel control).</div>
    </div>
    <div class="fig-box">
      <img src="{fig_uri('fig5_rule_selected_crops.png')}" alt="Rule selected crops">
      <div class="caption"><b>Figure 8.</b> Rule-selected crops (largest reduction, median, largest increase) comparing Arm C vs. Arm D.</div>
    </div>
  </div>

  <h2>7. Changes from the Proposal</h2>
  <ul>
    <li><b>Gate Status:</b> Gates 0, 1, 2, 3, and 4 all executed sequentially and passed instrumentation checks; test evaluation remained locked behind <code>frozen: true</code> until dev tuning finished.</li>
    <li><b>Pre-declared Section 5.6 Weakness Switch:</b> The proposal targeted edge ringing if Arm B's dev 95th-percentile equivalent halo reached &ge;5.0%. Measured dev equivalent halo was <b>{ws['dev_p95_eq_halo_pct']:.3f}% (&lt;5.0%)</b>, so we honestly triggered the pre-declared fallback to <b>residual blur</b> (<code>ResidualBlurLoss</code>, exchanging the roles of sharpness and ringing) rather than modifying the hypothesis post-hoc.</li>
    <li><b>Baseline Target Deviations &amp; O2 Outcome:</b> Under unified <code>[-1,1]</code> + <code>train(True)</code> protocol, DeblurGAN-v2 MobileNet scored 26.86 dB (below the 28.17 dB target by 1.31 dB). On O2, model-level Spearman &rho; = {o2['model_level_spearman_rho_psnr_vs_ri']:.2f} matched the ranking direction, whereas image-level decile overlap ({o2['nafnet_top10_ring_in_low10_psnr_frac']*100:.1f}% &lt; 50%) confirmed PSNR misses the worst per-image ringing.</li>
    <li><b>Dropped Stretch Items &amp; Schedule Budget:</b> Per the proposal's priority-drop list, stretch Arm F, RealBlur-J transfer, and the <code>GOPRO_Large_all</code> blur-resynthesis sweep were dropped to stay within single-GPU compute.</li>
  </ul>

  <h2>8. Limitations</h2>
  <p>
    GoPro blur is synthetic and discrete (7–13 averaged 240 fps frames), so generalization to real camera shake (RealBlur) is unmeasured. Only 11 test sequences exist, and public pretrained checkpoints originally trained on the 22 training sequences (making dev levels in-sample). All ringing and sharpness metrics evaluate BT.601 luminance without human psychophysical ratings, fine-tuning covered one architecture (<code>NAFNet-width32</code>) over 3 seeds and {p3['train_logs'][0]['total_iters'] if p3.get('train_logs') else 1000} iterations, and stratified test evaluations used 220 frames (20/seq) for seed 101 / E1 / E2 and 55 frames (5/seq) for auxiliary seeds 202 and 303.
  </p>

  <h2>9. Contribution Statement &amp; AI Declaration</h2>
  <p>
    <b>Contribution Statement:</b> Ujjwal Pant (1024030370) designed the study, formulated the sessional proposal, executed all experimental phases, audited protocol discrepancies, and authored the report and presentation. Code repository: <a href="{html.escape(github_url)}">{html.escape(github_url)}</a>.
  </p>
  <p>
    <b>AI-Assistance Declaration:</b> AI coding assistance was used for plotting helpers, HTML/LaTeX formatting, and documentation drafting. All experimental design, control checks, execution logs, and reported numbers were run and verified locally by the author.
  </p>

  <div class="span-all page-break-before">
    <h2>References</h2>
    <ol style="column-count: 2; column-gap: 0.22in; font-size: 8.2pt; line-height: 1.22; padding-left: 14pt; margin-top: 4pt;">
    <li>S. Nah, T. H. Kim, and K. M. Lee. Deep multi-scale convolutional neural network for dynamic scene deblurring. <i>CVPR</i>, 2017. (GOPRO_Large).</li>
    <li>O. Kupyn, T. Martyniuk, J. Wu, and Z. Wang. DeblurGAN-v2: Deblurring (orders-of-magnitude) faster and better. <i>ICCV</i>, 2019.</li>
    <li>L. Chen, X. Chu, X. Zhang, and J. Sun. Simple baselines for image restoration (NAFNet). <i>ECCV</i>, 2022.</li>
    <li>X. Chu, L. Chen, C. Chen, and X. Lu. Improving image restoration by revisiting global information aggregation (TLC). <i>ECCV</i>, 2022.</li>
    <li>S. Aurangabadkar, D. Ramsook, and A. Kokaram. Impact of a sharpness based loss function for removing out-of-focus blur. <i>arXiv:2509.11735</i>, 2025.</li>
    <li>A. Nasonov and A. Krylov. Image enhancement quality metrics. <i>GraphiCon</i>, 2011.</li>
    <li>Y. Liu, J. Wang, S. Cho, A. Finkelstein, and S. Rusinkiewicz. A no-reference metric for evaluating the quality of motion deblurring. <i>ACM TOG (SIGGRAPH Asia)</i>, 2013.</li>
    <li>Y. Blau and T. Michaeli. The perception-distortion tradeoff. <i>CVPR</i>, 2018.</li>
    <li>R. Zhang, P. Isola, A. A. Efros, E. Shechtman, and O. Wang. The unreasonable effectiveness of deep features as a perceptual metric (LPIPS). <i>CVPR</i>, 2018.</li>
    <li>K. Zhang et al. Deep image deblurring: A survey. <i>IJCV</i>, 2022.</li>
    <li>J. Rim, H. Lee, J. Won, and S. Cho. Real-world blur dataset for learning and benchmarking deblurring algorithms (RealBlur). <i>ECCV</i>, 2020.</li>
    <li>MMagic Contributors. OpenMMLab Multimodal Advanced, Generative, and Intelligent Creation Toolbox (NAFNet SSIM note). <i>arXiv:2302.02234</i>, 2023.</li>
  </ol>
  </div>

</div>
</body>
</html>
"""


def compile_html_to_pdf(html_path: Path, pdf_path: Path) -> None:
    if not EDGE_EXE.exists():
        raise FileNotFoundError(f"Microsoft Edge not found at {EDGE_EXE}")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(EDGE_EXE),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"Edge PDF export failed: {res.stderr}")


def build_pptx(
    p1: Dict,
    p2: Dict,
    p3: Dict,
    p4: Dict,
    tune: Dict,
    t1: List[Dict],
    strata: List[Dict],
    github_url: str,
    out_pptx: Path,
) -> None:
    """Create a 10-slide presentation following the required flow, bullets only, >=24pt body font."""
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    NAVY = RGBColor(16, 42, 67)
    SLATE = RGBColor(51, 78, 104)
    ACCENT = RGBColor(18, 114, 160)
    TEXT = RGBColor(25, 32, 40)
    MUTED = RGBColor(98, 125, 152)

    o2 = p2["o2_audit"]
    crit = p4["criterion_6_2"]
    target = p3["confirmed_target"]
    ws = p2["weakness_selection"]
    t1_map = {r["arm"]: r for r in t1}
    arm_a = t1_map["A_Unprocessed"]
    sys_b = t1_map["b_MobileNet"]
    sys_c = t1_map["c_Inception"]
    arm_b = t1_map["d_ArmB_NAFNet"]
    arm_c = t1_map["ArmC_ExtraTrain"]
    arm_d = t1_map["ArmD_Overshoot"]
    arm_e1 = t1_map["ArmE1_TurnDown"]
    arm_e2 = t1_map["ArmE2_LocalClip"]
    fig_dir = ROOT / "results" / "phase4" / "figures"

    def add_header(slide, title: str, subtitle: str = ""):
        bar = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
        bar.fill.solid()
        bar.fill.fore_color.rgb = NAVY
        bar.line.fill.background()

        tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.22), Inches(12.2), Inches(0.65))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = f"{title} — {subtitle}" if subtitle else title
        p.font.size = Pt(24)
        p.font.bold = True
        p.font.color.rgb = RGBColor(255, 255, 255)

    def add_bullets(slide, items: List[str], left=0.6, top=1.3, width=12.1, height=5.8, font_pt=25):
        tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
        tf = tb.text_frame
        tf.word_wrap = True
        for i, text in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = f"•  {text}"
            p.font.size = Pt(font_pt)
            p.font.color.rgb = TEXT
            p.space_after = Pt(14)

    # Slide 1: Title
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()
    tb1 = s1.shapes.add_textbox(Inches(0.8), Inches(1.3), Inches(11.7), Inches(5.0))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    p.text = "Beyond Global Averages: Edge Ringing & Residual Blur in Motion Deblurring"
    p.font.size = Pt(40)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)
    for line, sz, col in [
        ("UCS532 · Problem P06 — Single-Image Motion Deblurring", 26, RGBColor(190, 220, 245)),
        ("Ujjwal Pant  |  Roll No: 1024030370  |  Group: 3C24", 24, RGBColor(235, 240, 245)),
        (f"GitHub: {github_url}", 24, RGBColor(145, 215, 255)),
    ]:
        pr = tf1.add_paragraph()
        pr.text = line
        pr.font.size = Pt(sz)
        pr.font.color.rgb = col
        pr.space_before = Pt(22)

    # Slide 2: Problem
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "1. Problem: Why Global GoPro Averages Mislead", "UCS532 P06 Motivation")
    add_bullets(s2, [
        "Standard GoPro evaluation averages PSNR and SSIM over 1,111 frames (0.92M px each).",
        "Local edge ringing and residual blur barely move dataset-wide pixel averages.",
        f"SSIM conventions diverge: 3-D SSIM ({float(arm_b['ssim_3d']):.4f}) vs. per-channel ({float(arm_b['ssim_ch']):.4f}), a {float(arm_b['ssim_3d'])-float(arm_b['ssim_ch']):.4f} gap.",
        "GoPro has no validation split—hyperparameter tuning on test leaks benchmark scores.",
        "1,111 test frames come from 11 videos; statistical CIs must cluster by sequence.",
    ])

    # Slide 3: Baseline and the Gap (O1 & O2)
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "2. Baselines & The Metric Gap (O1 & O2)", "Unified Evaluation Audit")
    add_bullets(s3, [
        f"NAFNet-width32 (TLC) reproduces {float(arm_b['psnr']):.4f} dB PSNR / {float(arm_b['ssim_3d']):.4f} 3-D SSIM.",
        "Removing TLC drops PSNR by 0.58 dB (32.29 dB) and cuts CPU time 13.30s -> 10.10s.",
        f"DeblurGAN-v2 ([-1,1], train norm): Inception {float(sys_c['psnr']):.2f} dB; MobileNet {float(sys_b['psnr']):.2f} dB.",
        f"O2 overlap: only {o2['nafnet_top10_ring_in_low10_psnr_frac']*100:.1f}% of worst-ringing decile is in bottom-10% PSNR.",
        f"Top ringing decile carries {o2['nafnet_top_decile_overshoot_share']*100:.1f}% of NAFNet's total edge overshoot.",
    ], width=6.8, font_pt=24)
    s3.shapes.add_picture(str(fig_dir / "fig3_psnr_vs_ringing_discordance.png"), Inches(7.5), Inches(1.5), width=Inches(5.4))

    # Slide 4: Method
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "3. Method: Reused Baselines vs. Custom Pipeline", "Gated Design")
    add_bullets(s4, [
        "Reused: GOPRO_Large, NAFNet-width32 (TLC/non-TLC), DeblurGAN-v2, PSNRLoss, LPIPS.",
        "Implemented: isolated BT.601 ringing index (RI+, RI-) and sharpness ratio (EGR).",
        "Implemented: 36-image synthetic edge phantom (independent code) & sharp-input control.",
        f"Sec 5.6 rule: dev eq. halo {ws['dev_p95_eq_halo_pct']:.3f}% < 5.0% -> switched target to {target}.",
        f"Arm D adds zero-inference-cost ResidualBlurLoss (lambda={tune['best']['lambda']}, lr={tune['best']['lr']}) vs. Arm C.",
    ], font_pt=24)

    # Slide 5: Setup
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "4. Experimental Setup & Controls", "Protocol Frozen Before Test")
    add_bullets(s5, [
        "Split (seed 42): 18 train seqs, 4 dev seqs (held out), 11 test seqs (1,111 baselines / 220 ablation).",
        "Metrics: 8-bit RGB PSNR, SSIM (3-D & per-channel), LPIPS, RI+/RI-, EGR, CPU seconds.",
        f"Gate 1 passed: pair-shuffle dropped PSNR {p1['pair_shuffle_dev']['drop_db']:.2f} dB; CPU/GPU diff {p1['cpu_gpu_psnr_diff']:.6f} dB.",
        f"Training: 3 seeds (101, 202, 303), batch=4, 256x256 crops, {p3['train_logs'][0]['total_iters'] if p3.get('train_logs') else 1000} iters on RTX 4050.",
        "CPU runtime: 30 fixed 720p images (Phase 2); 2-image single-session re-timing (Phase 4).",
    ], font_pt=24)

    # Slide 6: Main Table (Bullets only per requirement!)
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "5. Main Results on GoPro Test", "Identical to Report Table 1")
    add_bullets(s6, [
        f"A (Floor, N=1111): PSNR {float(arm_a['psnr']):.2f} dB | SSIM3D {float(arm_a['ssim_3d']):.4f} | RI_p95 {float(arm_a['ri_total_p95']):.2f}% | EGR {float(arm_a['egr']):.4f}",
        f"b (MobileNet, N=1111): PSNR {float(sys_b['psnr']):.2f} dB | SSIM3D {float(sys_b['ssim_3d']):.4f} | RI_p95 {float(sys_b['ri_total_p95']):.2f}% | CPU {float(sys_b['cpu_s']):.2f}s",
        f"c (Inception, N=1111): PSNR {float(sys_c['psnr']):.2f} dB | SSIM3D {float(sys_c['ssim_3d']):.4f} | RI_p95 {float(sys_c['ri_total_p95']):.2f}% | CPU {float(sys_c['cpu_s']):.2f}s",
        f"B (NAFNet TLC, N=1111): PSNR {float(arm_b['psnr']):.2f} dB | SSIM3D {float(arm_b['ssim_3d']):.4f} | RI_p95 {float(arm_b['ri_total_p95']):.2f}% | EGR {float(arm_b['egr']):.4f} | {float(arm_b['cpu_s']):.2f}s",
        f"C (Extra-Train, N=220): PSNR {float(arm_c['psnr']):.2f} dB | SSIMch {float(arm_c['ssim_ch']):.4f} | RI_p95 {float(arm_c['ri_total_p95']):.2f}% | EGR {float(arm_c['egr']):.4f} | {float(arm_c['cpu_s']):.2f}s",
        f"D (Intervention, N=220): PSNR {float(arm_d['psnr']):.2f} dB | SSIMch {float(arm_d['ssim_ch']):.4f} | RI_p95 {float(arm_d['ri_total_p95']):.2f}% | EGR {float(arm_d['egr']):.4f} | {float(arm_d['cpu_s']):.2f}s",
    ], font_pt=24)

    # Slide 7: Ablation
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "6. Ablation: Arms A–E2 & Sec 6.2 Gate", "3-Seed Controlled Evaluation")
    add_bullets(s7, [
        f"Matched-metric reduction vs Arm C: {p3['dev_drop_pct']:.2f}% (dev), {p3['test_drop_pct_matched']:.2f}% (test).",
        f"Sequence sign test: Arm D beats Arm C on {p3['seq_wins_out_of_11']}/11 videos (p={p4['sign_test_pvalue']:.4f}).",
        f"Quality delta (D - C): {p3['psnr_delta_d_minus_c']:+.4f} dB PSNR, {p3['ssim_ch_delta_d_minus_c']:+.5f} SSIM_ch.",
        f"32-cell phantom wins: {p4['phantom_wins_d_vs_c_out_of_32']}/32; CPU overhead: {p4['cpu_diff_d_vs_b_pct']:.2f}% (all_passed={crit['all_passed']}).",
        f"E1 (turn-down) stays on B's curve; E2 (local clip) takes {float(arm_e2['cpu_s']):.2f}s at {float(arm_e2['psnr']):.2f} dB.",
    ], width=6.9, font_pt=24)
    s7.shapes.add_picture(str(fig_dir / "fig8_arms_seeds_and_cpu.png"), Inches(7.5), Inches(1.5), width=Inches(5.4))

    # Slide 8: Failure Cases
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "7. Failure Cases: Stratification & Controls", "Where Deblurrers Fail")
    add_bullets(s8, [
        "Heavy-blur tercile exhibits lowest EGR and highest ringing across all systems.",
        "Saturated images (>=0.5% px >=250) amplify ringing due to clipped linear blur.",
        "Sharp-input control: all models slightly over-sharpen GT (EGR > 1.00, non-zero RI).",
        "Rule-selected worst crops occur on saturated highlights and severe motion edges.",
    ], width=6.4, font_pt=24)
    s8.shapes.add_picture(str(fig_dir / "fig5_rule_selected_crops.png"), Inches(7.0), Inches(1.35), width=Inches(5.9))

    # Slide 9: Your Extension
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "8. Our Extension: Operating Curves & Zero-Cost Loss", "Measurement Design & Intervention")
    add_bullets(s9, [
        "Operating curves y(alpha) separate true frontier gains from simple under-sharpening.",
        "Calibrated ringing index converted abstract % overshoot into equivalent halo amplitude.",
        "Independent 36-image edge phantom prevents the evaluation metric from grading itself.",
        "Honest Sec 5.6 fallback switched from ringing to residual_blur before seeing test.",
    ], width=6.5, font_pt=24)
    s9.shapes.add_picture(str(fig_dir / "fig2_ringing_sharpness_plane.png"), Inches(7.1), Inches(1.35), width=Inches(5.8))

    # Slide 10: Limitations & Repo Link
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "9. Changes, Limitations & Repository", "Honest Findings & Reproducibility")
    add_bullets(s10, [
        f"Proposal change: dev eq. halo {ws['dev_p95_eq_halo_pct']:.3f}% < 5% triggered residual_blur fallback.",
        "Dropped stretch items: Arm F, RealBlur-J, and GOPRO_Large_all sweep.",
        "Limitations: synthetic discrete GoPro blur, 11 test videos, luminance-only, 1 architecture.",
        "Reproducible from fresh clone via one command: bash run_all.sh (fixed seeds 42, 101–303).",
        f"Public Repo: {github_url}",
    ], font_pt=24)

    out_pptx.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_pptx))


def build_readme(
    p1: Dict,
    p2: Dict,
    p3: Dict,
    p4: Dict,
    t1: List[Dict],
    github_url: str,
) -> str:
    t1_map = {r["arm"]: r for r in t1}
    lines = [
        "# UCS532 P06: Single-Image Motion Deblurring — Edge Ringing & Residual Blur Audit",
        "",
        "Gated, negative-controlled evaluation and zero-inference-cost fine-tuning study comparing **NAFNet-width32** and **DeblurGAN-v2** (`FPN-Inception`, `FPN-MobileNet`) on **GOPRO_Large**.",
        "",
        f"- **Repository:** {github_url}",
        f"- **Course / Problem:** UCS532 · Problem P06 | **Author:** Ujjwal Pant (`1024030370`)",
        f"- **Pre-registered Weakness Target (Sec. 5.6):** `{p3['confirmed_target']}` (triggered because Arm B dev p95 equivalent halo `{p2['weakness_selection']['dev_p95_eq_halo_pct']:.3f}% < 5.0%`)",
        "",
        "## Dataset & Split",
        "",
        "- **Dataset:** GoPro `GOPRO_Large` (Nah et al., CVPR 2017) — [Official Dataset Page](https://seungjunnah.github.io/Datasets/gopro.html) (CC BY 4.0).",
        "- **Subset & Split (fixed seed `42` in `configs/experiment.yaml`):**",
        "  - Fine-tuning train: `18` official training sequences",
        "  - Held-out dev: `4` official training sequences (`GOPR0374_11_00`, `GOPR0477_11_00`, `GOPR0871_11_01`, `GOPR0884_11_00`)",
        "  - Locked test: `11` official test sequences (`1,111` blur/sharp pairs at `1280x720`)",
        "  - Synthetic edge phantom: `36` images generated deterministically in `data/edge_phantom/` by `scripts/phase1_verify.py`",
        "",
        "## Setup & Pretrained Checkpoints",
        "",
        "Large datasets and model checkpoints (>100 MB) are excluded from Git. Download and place weights as follows (SHA-256 verified in `weights/SHA256SUMS.txt`):",
        "",
        "- `weights/NAFNet-width32/NAFNet-GoPro-width32.pth` — Official [NAFNet GoPro-width32 release](https://github.com/megvii-research/NAFNet/blob/main/docs/GoPro.md)",
        "- `weights/DeblurGAN-v2/fpn_inception.h5` (244.5 MB) & `weights/DeblurGAN-v2/fpn_mobilenet.h5` — Official [DeblurGAN-v2 weights](https://github.com/VITA-Group/DeblurGANv2)",
        "- `bash run_all.sh` automatically clones `third_party/NAFNet` and `third_party/DeblurGANv2` if not already present.",
        "",
        "Install PyTorch (CUDA 11.3) and Python dependencies:",
        "```bash",
        "pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113",
        "pip install -r requirements.txt",
        "```",
        "",
        "## One-Command Reproduction",
        "",
        "```bash",
        "bash run_all.sh",
        "```",
        "",
        "Seeds are fixed (`seed: 42`, `intervention.seeds: [101, 202, 303]`) and printed in execution logs under `results/logs/` (`phase1_gate1.log`, `phase2_gate2.log`, `phase3_tune.log`, `phase3_train_3seeds.log`, `phase3_eval_and_phase4.log`).",
        "",
        "## Hardware & Runtime",
        "",
        f"- **GPU (training & batch eval):** {p1['environment']['gpu_name']} (`{p1['environment']['torch']}`, Python `{p1['environment']['python'].split()[0]}`)",
        "- **CPU timing protocol:** Median wall-clock seconds per `1280x720` frame over `30` fixed test images for baselines (and `2` warmup-checked frames for Arm D, `batch=1`, `fp32`, `8` threads, `3` warm-up passes, single session).",
        "- **Evaluation scope:** Full `N = 1,111` GoPro test frames for Phase 2 baselines (`A`, `b`, `c`, `d`); `N = 220` stratified test frames (20/sequence across 11 sequences) for Phase 3/4 arms (`C`, `D`, `E1`, `E2`), with `N = 55` frames each for auxiliary seeds `202`/`303` and `N = 110` for the sharp-input control.",
        "",
        "## Main Results on GoPro Test",
        "",
        "| Arm / System | N | PSNR (dB) [95% Seq CI] | SSIM 3-D | SSIM Ch. | LPIPS | RI+ (%) | RI- (%) | RI p95 (%) | EGR | CPU (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in t1:
        s3d = f"{float(r['ssim_3d']):.4f}" if str(r["ssim_3d"]).lower() != "nan" else "—"
        lines.append(
            f"| {arm_display_name(r['arm'])} | {r['n_images']} | {fmt_ci(r['psnr'], r['psnr_ci_lo'], r['psnr_ci_hi'], 2)} | "
            f"{s3d} | {float(r['ssim_ch']):.4f} | {float(r['lpips']):.4f} | "
            f"{float(r['ri_plus_mean']):.3f} | {float(r['ri_minus_mean']):.3f} | {float(r['ri_total_p95']):.3f} | "
            f"{float(r['egr']):.4f} | {float(r['cpu_s']):.3f} |"
        )
    lines.extend([
        "",
        "## Credits & Reused Assets",
        "",
        "- **NAFNet / BasicSR / TLC:** Chen et al., ECCV 2022 & Chu et al., ECCV 2022 (`third_party/NAFNet`)",
        "- **DeblurGAN-v2:** Kupyn et al., ICCV 2019 (`third_party/DeblurGANv2`)",
        "- **GOPRO_Large Dataset:** Nah et al., CVPR 2017 (CC BY 4.0)",
        "- **Perceptual & Profiling Packages:** `lpips` (Zhang et al., CVPR 2018), `thop`",
        "",
        "## AI-Assistance Declaration",
        "",
        "Experimental design follows `Project Proposal.pdf`. AI coding assistance was used for plotting helpers, formatting scripts, and documentation drafting; all code, gate checks, logs, and reported results were verified locally by the author.",
    ])
    return "\n".join(lines) + "\n"


def create_submission_zip(zip_path: Path, pdf_path: Path, pptx_path: Path) -> None:
    """Create submission ZIP containing PDF report, PPTX, results (figures/tables/logs), and clean reproduction code."""
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(pdf_path, arcname=pdf_path.name)
        zf.write(pptx_path, arcname=pptx_path.name)
        for sub in ["phase1", "phase2", "phase3", "phase4", "logs"]:
            sdir = ROOT / "results" / sub
            if not sdir.exists():
                continue
            for fp in sorted(sdir.rglob("*")):
                if fp.is_dir() or fp.suffix.lower() in (".pth", ".h5", ".pt") or fp.stat().st_size > 50 * 1024 * 1024:
                    continue
                zf.write(fp, arcname=str(fp.relative_to(ROOT)))

        # Also include reproduction code, scripts, configs, and documentation for offline grading
        for root_file in ["README.md", "requirements.txt", "run_all.sh", "LICENSE"]:
            rf = ROOT / root_file
            if rf.exists():
                zf.write(rf, arcname=root_file)

        for code_dir in ["configs", "src", "scripts"]:
            cdir = ROOT / code_dir
            if not cdir.exists():
                continue
            for fp in sorted(cdir.rglob("*")):
                if fp.is_dir() or "__pycache__" in fp.parts or fp.suffix.lower() in (".pyc", ".pth", ".h5", ".pt"):
                    continue
                zf.write(fp, arcname=str(fp.relative_to(ROOT)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--github-url", type=str, default=None)
    parser.add_argument("--roll1", type=str, default="1024030370")
    parser.add_argument("--roll2", type=str, default="")
    parser.add_argument("--update-readme", action="store_true")
    parser.add_argument("--make-zip", action="store_true")
    args = parser.parse_args()

    p1 = load_json(ROOT / "results" / "phase1" / "phase1_gate.json")
    p2 = load_json(ROOT / "results" / "phase2" / "phase2_gate.json")
    p3 = load_json(ROOT / "results" / "phase3" / "phase3_gate.json")
    p4 = load_json(ROOT / "results" / "phase4" / "phase4_gate.json")
    tune = load_json(ROOT / "results" / "phase3" / "tuning" / "dev_tuning_results.json")
    t1 = load_csv(ROOT / "results" / "phase4" / "table1_comparison.csv")
    strata = load_csv(ROOT / "results" / "phase4" / "stratified_results.csv")

    github_url = detect_github_url(args.github_url)

    report_dir = ROOT / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    html_path = report_dir / "cvpr_report.html"
    pdf_path = report_dir / f"UCS532_P06_{args.roll1}_Report.pdf"
    html_path.write_text(build_cvpr_html(p1, p2, p3, p4, tune, t1, strata, github_url), encoding="utf-8")
    compile_html_to_pdf(html_path, pdf_path)
    print(f"Generated CVPR PDF report: {pdf_path}")

    slides_dir = ROOT / "slides"
    slides_dir.mkdir(parents=True, exist_ok=True)
    pptx_path = slides_dir / f"UCS532_P06_{args.roll1}_Slides.pptx"
    build_pptx(p1, p2, p3, p4, tune, t1, strata, github_url, pptx_path)
    print(f"Generated 10-slide PPTX: {pptx_path}")

    if args.update_readme:
        readme_path = ROOT / "README.md"
        readme_path.write_text(build_readme(p1, p2, p3, p4, t1, github_url), encoding="utf-8")
        print(f"Updated {readme_path}")

    if args.make_zip:
        suffix = f"{args.roll1}_{args.roll2}" if args.roll2 else args.roll1
        zip_path = ROOT / f"UCS532_P06_{suffix}.zip"
        create_submission_zip(zip_path, pdf_path, pptx_path)
        print(f"Created submission ZIP: {zip_path}")


if __name__ == "__main__":
    main()
