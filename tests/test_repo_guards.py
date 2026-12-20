#!/usr/bin/env python3
"""Positive and negative unit tests for scripts/check_repo.py and scripts/repo_ops.py."""

from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import check_repo  # noqa: E402
import repo_ops  # noqa: E402


def test_ops_safety_pkill_positive_and_negative():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        doc = root / "TOOLING.md"
        doc.write_text(
            "\n".join(
                [
                    "# Ops",
                    "Prose mentioning `pkill -f \"vllm serve\"` is fine outside fences.",
                    "```fish",
                    "# Comment mentioning pkill -f 'vllm serve' is ignored",
                    "colab ssh -s s1 -- 'pkill -f \"[v]llm serve\" || true' </dev/null",
                    "colab ssh -s s1 -- 'pkill -x vllm || true' </dev/null",
                    "colab ssh -s s1 -- 'pkill -f \"^vllm serve\" || true' </dev/null",
                    "colab ssh -s s1 -- 'pkill -f \"vllm serve\" || true' </dev/null",
                    "```",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        viols = check_repo.check_ops_safety(
            root, doc_paths=["TOOLING.md"], script_paths=[], frozen_paths=set()
        )
        assert len(viols) == 1, f"Expected exactly 1 pkill violation, got: {viols}"
        assert viols[0].line == 8 and "vllm serve" in viols[0].message


def test_ops_safety_script_frozen_exemption_and_inline_context():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "colab").mkdir()
        # Frozen script must be exempted even if it has inline ssh pkill
        (root / "colab/frozen.sh").write_text(
            "ssh host -- 'pkill -f \"vllm serve\"'\n", encoding="utf-8"
        )
        # Non-frozen script doing standalone pkill (not inline ssh/bash -c) is allowed
        (root / "colab/local_ok.sh").write_text(
            "#!/usr/bin/env bash\npkill -f 'vllm serve' || true\n", encoding="utf-8"
        )
        # Non-frozen script doing inline bash -c with unbracketed pkill -f must fail
        (root / "colab/remote_bad.sh").write_text(
            "#!/usr/bin/env bash\nbash -c 'pkill -f \"vllm serve\" || true'\n",
            encoding="utf-8",
        )
        # Non-frozen script doing inline ssh with bracketed [v]llm serve must pass
        (root / "colab/remote_ok.sh").write_text(
            "#!/usr/bin/env bash\nssh host -- 'pkill -f \"[v]llm serve\" || true'\n",
            encoding="utf-8",
        )
        # Non-frozen Python script: docstring is exempted, live command literal is flagged
        (root / "colab/py_helper.py").write_text(
            'def f():\n    """Docstring example: ssh host -- \'pkill -f "vllm serve"\'"""\n'
            '    return "bash -c \'pkill -f \\"vllm serve\\"\'"\n',
            encoding="utf-8",
        )
        viols = check_repo.check_ops_safety(
            root,
            doc_paths=[],
            script_paths=[
                "colab/frozen.sh",
                "colab/local_ok.sh",
                "colab/remote_bad.sh",
                "colab/remote_ok.sh",
                "colab/py_helper.py",
            ],
            frozen_paths={"colab/frozen.sh"},
        )
        got = sorted((v.path, v.line) for v in viols)
        assert got == [("colab/py_helper.py", 3), ("colab/remote_bad.sh", 2)], f"Unexpected: {got}"


def test_ops_safety_fish_and_nix_store_positive_and_negative():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        doc = root / "DOC.md"
        doc.write_text(
            "\n".join(
                [
                    "Placeholder /nix/store/<hash>-python3-3.14.10-env is allowed.",
                    "Real hash /nix/store/hpmkh1724akn227hdb88g842kjqsdzh9-python3-3.14.10-env fails.",
                    "```bash",
                    "export OK_IN_BASH=1",
                    "unset ALSO_OK_IN_BASH",
                    "```",
                    "```fish",
                    "# comment: do not use export FOO=1 or unset BAR",
                    "set -gx GEO_RSI_SANDBOX_MODE podman",
                    "set -e GEMINI_API_KEY",
                    "export BAD_IN_FISH=1",
                    "unset BAD_UNSET_IN_FISH",
                    "```",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        viols = check_repo.check_ops_safety(
            root, doc_paths=["DOC.md"], script_paths=[], frozen_paths=set()
        )
        lines = sorted((v.line, v.message) for v in viols)
        assert [ln for ln, _ in lines] == [2, 11, 12], f"Unexpected violations: {lines}"


def test_doc_links_special_filenames_anchors_and_fences():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "docs").mkdir()
        (root / "docs/面向Gemini的审计回答.md").write_text("# ok\n", encoding="utf-8")
        (root / "docs/my file (v1.0-rc1).md").write_text("# ok\n", encoding="utf-8")
        (root / "README.md").write_text(
            "\n".join(
                [
                    "[Valid UTF-8](docs/面向Gemini的审计回答.md#section-1)",
                    "[Valid URL-encoded](docs/my%20file%20%28v1.0-rc1%29.md)",
                    "[Valid External](https://example.com/missing)",
                    "[Valid Anchor](#local-heading)",
                    "`[Ignored Inline Code](does/not/exist.md)`",
                    "```markdown",
                    "[Ignored In Fence](also/missing.md)",
                    "```",
                    "[Broken Link](docs/missing_file.md)",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        viols = check_repo.check_doc_links(root, doc_paths=["README.md"])
        assert len(viols) == 1, f"Expected 1 broken link, got: {viols}"
        assert viols[0].line == 9 and "missing_file.md" in viols[0].message


def test_cli_flag_drift_positive_negative_and_prerelease_values():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "tool.py").write_text(
            "\n".join(
                [
                    "import argparse",
                    "p = argparse.ArgumentParser()",
                    "p.add_argument('--api-base-url')",
                    "p.add_argument('--version-tag')",
                    "sub = p.add_subparsers(dest='cmd')",
                    "s = sub.add_parser('run')",
                    "s.add_argument('--workers', type=int)",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        (root / "DOC.md").write_text(
            "\n".join(
                [
                    "```fish",
                    "python3 tool.py run \\",
                    "  --api-base-url http://127.0.0.1:18000 \\",
                    "  --version-tag=0.35.0rc1.dev910+g807e9d0be \\",
                    "  --workers 4 -- --not-a-tool-flag",
                    "python3 tool.py \\",
                    "  --api-url http://wrong",
                    "```",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        viols = check_repo.check_cli_flag_drift(root, doc_paths=["DOC.md"])
        assert len(viols) == 1, f"Expected 1 CLI drift violation, got: {viols}"
        assert viols[0].line == 6 and "--api-url" in viols[0].message


def test_git_hygiene_positive_and_negative():
    sample_tracked = [
        "README.md",
        "docs/gemini-review/01-fairness-audit.md",
        "docs/gemini-review/05-gemini-response.md",
        "benchmarks/rq2_rns_confirmatory/manifest.json",
        "docs/claude-inbox/REQ-001.md",
        "docs/gemini-review/06-1214-open-issues.md",
        "docs/gemini-review/14-1219-a2-h6-adoption-probe-review.md",
        "benchmarks/rq2_p2a_confirmatory/manifest.json",
        ".work/g4_api_key",
    ]
    viols = check_repo.check_git_hygiene(REPO_ROOT, tracked_files=sample_tracked)
    flagged = {v.path for v in viols}
    assert flagged == {
        "docs/claude-inbox/REQ-001.md",
        "docs/gemini-review/06-1214-open-issues.md",
        "docs/gemini-review/14-1219-a2-h6-adoption-probe-review.md",
        "benchmarks/rq2_p2a_confirmatory/manifest.json",
        ".work/g4_api_key",
    }, f"Unexpected hygiene flags: {flagged}"


def test_repo_ops_transport_audit_and_serve_provenance():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 1. transport-audit: result.json + log.jsonl fallback, never leaks pass rate
        run_root = root / "runs_sample"
        c1 = run_root / "a7_active" / "case_001"
        c2 = run_root / "a7_active" / "case_002"
        c3 = run_root / "a5_passive" / "case_003"
        for d in (c1, c2, c3):
            d.mkdir(parents=True)
        (c1 / "result.json").write_text(
            json.dumps({"termination": "transport_error", "error": "ConnectError refused", "llm_turns": 0}),
            encoding="utf-8",
        )
        (c2 / "result.json").write_text(
            json.dumps({"termination": "api_error", "error": "", "llm_turns": 2}),
            encoding="utf-8",
        )
        (c2 / "log.jsonl").write_text(
            json.dumps({"event": "api_error", "error": "HTTP 503 overloaded"}) + "\n",
            encoding="utf-8",
        )
        (c3 / "result.json").write_text(
            json.dumps({"termination": "final", "passed": True, "llm_turns": 5}),
            encoding="utf-8",
        )
        summary = repo_ops.audit_transport_errors(run_root)
        assert summary == {"a7_active": {"connect_error": 1, "http_5xx": 1, "llm_turns_0": 1}}, summary

        # 2. extract-serve-provenance: writes 0600 key, strips api_key, rejects wrong gemma4 template SHA
        sr_ok = root / "serve_ready_ok.json"
        sr_ok.write_text(
            json.dumps(
                {
                    "api_key": "sk-geo-deadbeef",
                    "profile": "gemma4",
                    "served_model_name": "gemma4-26b-a4b-fp8",
                    "chat_template_sha256": repo_ops.EXPECTED_GEMMA4_TEMPLATE_SHA256,
                }
            ),
            encoding="utf-8",
        )
        key_out = root / "keys" / "g4_key"
        prov_out = root / "prov" / "serve_provenance.json"
        prov = repo_ops.extract_serve_provenance(sr_ok, key_out, prov_out, delete_input=True)
        assert not sr_ok.exists()
        assert key_out.read_text(encoding="utf-8") == "sk-geo-deadbeef\n"
        assert stat.S_IMODE(os.stat(key_out).st_mode) == 0o600
        saved_prov = json.loads(prov_out.read_text(encoding="utf-8"))
        assert "api_key" not in saved_prov and prov["served_model_name"] == "gemma4-26b-a4b-fp8"

        sr_bad = root / "serve_ready_bad.json"
        sr_bad.write_text(
            json.dumps(
                {
                    "api_key": "sk-geo-deadbeef",
                    "profile": "gemma4",
                    "chat_template_sha256": "0" * 64,
                }
            ),
            encoding="utf-8",
        )
        try:
            repo_ops.extract_serve_provenance(sr_bad, root / "k2", root / "p2")
            raise AssertionError("Expected ValueError on mismatched gemma4 template SHA")
        except ValueError as exc:
            assert "chat_template_sha256 mismatch" in str(exc)


def test_frozen_digests_labels_and_calibration_use_report_sha256():
    import hashlib

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "docs").mkdir(parents=True)
        (root / "results/p2b_adoption").mkdir(parents=True)
        (root / "tools").mkdir(parents=True)

        dummy_py = root / "tools/dummy.py"
        dummy_py.write_text("x = 1\n", encoding="utf-8")
        dummy_sha = hashlib.sha256(dummy_py.read_bytes()).hexdigest()

        raw_json = root / "results/other.json"
        raw_json.write_text('{"k": 1}\n', encoding="utf-8")
        raw_json_sha = hashlib.sha256(raw_json.read_bytes()).hexdigest()

        cal_report_sha = "a" * 64
        labels_report_sha = "b" * 64
        cal_path = root / "results/p2b_adoption/calibration.json"
        labels_path = root / "results/p2b_adoption/labels.json"
        cal_path.write_text(json.dumps({"report_sha256": cal_report_sha, "kind": "calibration"}), encoding="utf-8")
        labels_path.write_text(json.dumps({"report_sha256": labels_report_sha, "kind": "candidate_labels"}), encoding="utf-8")
        # Confirm raw file SHAs differ from report_sha256 so this genuinely tests report_sha256 verification.
        assert hashlib.sha256(cal_path.read_bytes()).hexdigest() != cal_report_sha
        assert hashlib.sha256(labels_path.read_bytes()).hexdigest() != labels_report_sha

        (root / "docs/PREREG_V2A.md").write_text(
            f"## 2.1 Frozen\n| `tools/dummy.py` | `{dummy_sha}` |\n## 2.2 Next\n",
            encoding="utf-8",
        )
        (root / "docs/PREREG_V2B.md").write_text(
            "\n".join(
                [
                    "### 6.1 Code",
                    f"| `tools/dummy.py` | dummy | `{dummy_sha}` |",
                    f"| `results/other.json` | raw json | `{raw_json_sha}` |",
                    "### 6.2 Other",
                    "### 6.4 Adoption",
                    f"| cal | `results/p2b_adoption/calibration.json` | `{cal_report_sha}` |",
                    f"| lbl | `results/p2b_adoption/labels.json` | `{labels_report_sha}` |",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        assert check_repo.check_frozen_digests(root) == []

        # Tampering labels.json's report_sha256 must fail closed.
        labels_path.write_text(json.dumps({"report_sha256": "c" * 64, "kind": "candidate_labels"}), encoding="utf-8")
        viols = check_repo.check_frozen_digests(root)
        assert len(viols) == 1, f"Expected 1 violation for tampered labels.json, got: {viols}"
        assert viols[0].path == "results/p2b_adoption/labels.json" and "§6.4" in viols[0].message


def test_live_repo_frozen_and_hygiene_checks_pass():
    assert check_repo.check_frozen_digests(REPO_ROOT) == []
    assert check_repo.check_git_hygiene(REPO_ROOT) == []


def main() -> int:
    test_ops_safety_pkill_positive_and_negative()
    test_ops_safety_script_frozen_exemption_and_inline_context()
    test_ops_safety_fish_and_nix_store_positive_and_negative()
    test_doc_links_special_filenames_anchors_and_fences()
    test_cli_flag_drift_positive_negative_and_prerelease_values()
    test_git_hygiene_positive_and_negative()
    test_repo_ops_transport_audit_and_serve_provenance()
    test_frozen_digests_labels_and_calibration_use_report_sha256()
    test_live_repo_frozen_and_hygiene_checks_pass()
    print("ALL REPO GUARD & OPS TESTS PASSED (9/9)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
