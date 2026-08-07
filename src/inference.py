"""Feasibility probe: can the container reach and use the shared OpenStructure
install and the PLINDER data on the cluster's Lustre filesystem?

The question this answers is not "does OpenStructure work" — it demonstrably
works on the login node — but "is the account-level shared directory bound
into the Apptainer container the job runs in, and does a conda environment
built against the login node's glibc still run under the container's newer
one". Both are invisible from anywhere except inside a real run.

Every check records what it saw rather than raising, so one failure does not
hide the results of the checks after it.
"""

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def _run(cmd, timeout, cwd=None):
    """Run a command, capturing everything. Never raises."""
    try:
        p = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd,
        )
        return {
            "cmd": " ".join(str(c) for c in cmd),
            "returncode": p.returncode,
            "stdout": p.stdout[-4000:],
            "stderr": p.stderr[-4000:],
        }
    except FileNotFoundError as e:
        return {"cmd": " ".join(str(c) for c in cmd), "returncode": None, "error": f"not found: {e}"}
    except subprocess.TimeoutExpired:
        return {"cmd": " ".join(str(c) for c in cmd), "returncode": None, "error": f"timeout after {timeout}s"}
    except Exception as e:  # noqa: BLE001 - a probe must not die on an unexpected error
        return {"cmd": " ".join(str(c) for c in cmd), "returncode": None, "error": repr(e)}


def _path_facts(p):
    path = Path(p)
    facts = {"path": str(path), "exists": path.exists()}
    if not facts["exists"]:
        return facts
    facts["is_dir"] = path.is_dir()
    facts["readable"] = os.access(path, os.R_OK)
    facts["executable"] = os.access(path, os.X_OK)
    facts["writable"] = os.access(path, os.W_OK)
    if path.is_symlink():
        facts["symlink_to"] = os.readlink(path)
    if path.is_dir() and facts["readable"]:
        try:
            entries = sorted(os.listdir(path))
            facts["n_entries"] = len(entries)
            facts["sample_entries"] = entries[:8]
        except OSError as e:
            facts["listdir_error"] = repr(e)
    return facts


def check_environment():
    """What machine are we actually on, and are we inside Apptainer?"""
    out = {
        "arch": platform.machine(),
        "python": sys.version.split()[0],
        "cwd": os.getcwd(),
        "in_apptainer": bool(os.environ.get("APPTAINER_CONTAINER")),
        "apptainer_container": os.environ.get("APPTAINER_CONTAINER"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_node": os.environ.get("SLURMD_NODENAME"),
    }
    try:
        out["os_release"] = Path("/etc/os-release").read_text().splitlines()[0]
    except OSError:
        out["os_release"] = None
    # The container's glibc: a conda env built against the login node's 2.39
    # runs here only if this one is >= that.
    out["ldd_version"] = _run(["ldd", "--version"], timeout=30).get("stdout", "").splitlines()[:1]
    return out


def check_mounts(account_dir):
    """Which filesystems are actually bound in? This is the decisive fact:
    if the bind covers only the per-user job directory, the account-level
    shared install is invisible no matter what its permissions say."""
    out = {}
    try:
        mounts = Path("/proc/mounts").read_text().splitlines()
        out["all_mount_count"] = len(mounts)
        out["data1_mounts"] = [m for m in mounts if "/data1" in m]
        out["lustre_mounts"] = [m for m in mounts if "lustre" in m.lower()]
    except OSError as e:
        out["error"] = repr(e)
    out["apptainer_bind_env"] = os.environ.get("APPTAINER_BIND")
    # Walk up from the account dir so a partial bind is visible as the exact
    # level at which the path stops existing.
    out["path_walk"] = [_path_facts(p) for p in ["/data1", account_dir]]
    return out


def check_ost_binary(ost_bin, timeout):
    """Is the shared OST executable present, and does it actually run here?"""
    out = {"path_facts": _path_facts(ost_bin)}
    if not Path(ost_bin).exists():
        out["verdict"] = "absent"
        return out
    out["help"] = _run([ost_bin, "--help"], timeout=timeout)
    out["action_help"] = _run([ost_bin, "compare-ligand-structures", "--help"], timeout=timeout)
    ran = out["help"].get("returncode") == 0
    out["verdict"] = "runs" if ran else "present_but_fails"
    return out


def check_ost_python(ost_python, timeout):
    """The Python API is what a scorer would import, so check it separately
    from the CLI — they can fail independently."""
    out = {"path_facts": _path_facts(ost_python)}
    if not Path(ost_python).exists():
        out["verdict"] = "absent"
        return out
    code = (
        "import json, ost;"
        "d={'ost_version': ost.__version__};"
        "from ost.mol.alg import ligand_scoring_lddtpli as m;"
        "d['lddtpli_import']=True;"
        "d['has_scorer']=hasattr(m,'LDDTPLIScorer');"
        "print('PROBE_JSON'+json.dumps(d))"
    )
    out["run"] = _run([ost_python, "-c", code], timeout=timeout)
    for line in out["run"].get("stdout", "").splitlines():
        if line.startswith("PROBE_JSON"):
            out["parsed"] = json.loads(line[len("PROBE_JSON"):])
    # Is the plinder package itself importable from this environment?
    out["plinder_import"] = _run(
        [ost_python, "-c", "import plinder, sys; print('plinder', plinder.__version__)"],
        timeout=timeout,
    )
    out["verdict"] = "usable" if "parsed" in out else "present_but_fails"
    return out


def check_plinder_data(plinder_dir, test_dir):
    """Is the downloaded PLINDER test split readable, and does a system have
    the files lDDT-PLI scoring needs?"""
    out = {
        "plinder_dir": _path_facts(plinder_dir),
        "test_dir": _path_facts(test_dir),
    }
    tdir = Path(test_dir)
    if not (tdir.exists() and os.access(tdir, os.R_OK)):
        out["verdict"] = "unreadable"
        return out
    try:
        entries = sorted(os.listdir(tdir))
    except OSError as e:
        out["verdict"] = "unreadable"
        out["error"] = repr(e)
        return out

    systems = [e for e in entries if (tdir / e).is_dir()]
    index_files = [e for e in entries if not (tdir / e).is_dir()]
    out["n_systems"] = len(systems)
    out["index_files"] = index_files
    out["sample_systems"] = systems[:5]

    if systems:
        s = tdir / systems[0]
        out["example_system"] = {
            "system_id": systems[0],
            "files": sorted(os.listdir(s)),
            "system_cif_readable": os.access(s / "system.cif", os.R_OK),
        }
        lig = s / "ligand_files"
        if lig.is_dir():
            out["example_system"]["ligand_files"] = sorted(os.listdir(lig))
    out["verdict"] = "readable" if systems else "empty"
    return out


def score_one_system(ost_bin, system_dir, workdir, radius, timeout):
    """Run a real lDDT-PLI computation end to end.

    The reference is scored against itself, so a working toolchain must
    return ~1.0. That makes the check self-validating: it distinguishes
    "the command ran" from "the command produced a meaningful number",
    which matters because OST can return no score at all without erroring.
    """
    system_dir = Path(system_dir)
    ref = system_dir / "system.cif"
    out = {"system_id": system_dir.name, "reference": str(ref)}
    if not ref.exists():
        out["verdict"] = "no_reference"
        return out

    result_json = Path(workdir) / f"ost_{system_dir.name}.json"
    cmd = [
        ost_bin, "compare-ligand-structures",
        "-m", str(ref),
        "-r", str(ref),
        "--lddt-pli",
        "--lddt-pli-radius", str(radius),
        "--lddt-pli-add-mdl-contacts",
        "-o", str(result_json),
    ]
    out["run"] = _run(cmd, timeout=timeout, cwd=workdir)

    if result_json.exists():
        try:
            data = json.loads(result_json.read_text())
        except (OSError, json.JSONDecodeError) as e:
            out["verdict"] = "unparsable_output"
            out["error"] = repr(e)
            return out
        pli = data.get("lddt_pli") or {}
        scores = pli.get("assigned_scores") or []
        out["ost_version"] = data.get("ost_version")
        out["status"] = data.get("status")
        out["n_assigned"] = len(scores)
        out["scores"] = [
            {
                "model_ligand": s.get("model_ligand"),
                "reference_ligand": s.get("reference_ligand"),
                "score": s.get("score"),
                "coverage": s.get("coverage"),
                "lddt_pli_n_contacts": s.get("lddt_pli_n_contacts"),
            }
            for s in scores
        ]
        # A ligand OST could not match is reported as a reason here rather
        # than scored zero, and is then dropped from any average — so it has
        # to be read explicitly or a failure looks like a good result.
        out["reference_ligand_unassigned_reason"] = pli.get("reference_ligand_unassigned_reason")
        out["model_ligand_unassigned_reason"] = pli.get("model_ligand_unassigned_reason")
        if scores:
            vals = [s["score"] for s in out["scores"] if isinstance(s["score"], (int, float))]
            out["max_score"] = max(vals) if vals else None
            # Self-comparison must be ~1.0; anything less means the toolchain
            # ran but is not computing what we think it is.
            out["verdict"] = "scored" if (vals and max(vals) > 0.99) else "scored_but_unexpected"
        else:
            out["verdict"] = "ran_but_no_scores"
    else:
        out["verdict"] = "no_output_file"
    return out


def run(cfg, results_dir, run_id):
    sh = cfg["shared"]
    sc = cfg["scoring"]
    timeout = int(sc["timeout_sec"])

    outdir = Path(results_dir) / run_id
    outdir.mkdir(parents=True, exist_ok=True)

    report = {"run_id": run_id}
    report["environment"] = check_environment()
    report["mounts"] = check_mounts(sh["account_dir"])
    report["ost_binary"] = check_ost_binary(sh["ost_bin"], timeout)
    report["ost_python"] = check_ost_python(sh["ost_python"], timeout)
    report["plinder_data"] = check_plinder_data(sh["plinder_dir"], sh["plinder_test_dir"])

    # Writability: the job directory must be writable, and we record whether
    # the shared account directory is read-only, since a persistent cache
    # across runs would depend on that.
    report["writability"] = {
        "job_dir_writable": os.access(os.getcwd(), os.W_OK),
        "account_dir_writable": os.access(sh["account_dir"], os.W_OK),
    }

    # End-to-end scoring, only if both halves are actually available.
    report["scoring"] = {"attempted": False, "systems": []}
    if (
        report["ost_binary"]["verdict"] == "runs"
        and report["plinder_data"]["verdict"] == "readable"
    ):
        report["scoring"]["attempted"] = True
        tdir = Path(sh["plinder_test_dir"])
        systems = [e for e in sorted(os.listdir(tdir)) if (tdir / e).is_dir()]
        for sysname in systems[: int(sc["n_systems"])]:
            report["scoring"]["systems"].append(
                score_one_system(sh["ost_bin"], tdir / sysname, outdir, sc["lddt_pli_radius"], timeout)
            )

    (outdir / "probe_report.json").write_text(json.dumps(report, indent=2, default=str))
    return report


def summarize(report):
    """Print a readable verdict block plus the machine-parsed line."""
    env = report["environment"]
    ost = report["ost_binary"]
    ostpy = report["ost_python"]
    data = report["plinder_data"]
    scoring = report["scoring"]

    print("=" * 70)
    print("SHARED OST / PLINDER FEASIBILITY PROBE")
    print("=" * 70)
    print(f"arch={env['arch']}  in_apptainer={env['in_apptainer']}  node={env['slurm_node']}")
    print(f"os={env['os_release']}  glibc={env['ldd_version']}")
    print()
    print(f"[mounts]  /data1 visible: {report['mounts']['path_walk'][0]['exists']}")
    print(f"[mounts]  account dir visible: {report['mounts']['path_walk'][1]['exists']}")
    for m in report["mounts"].get("data1_mounts", []):
        print(f"[mounts]  {m}")
    print()
    print(f"[ost cli]     {ost['verdict']}")
    print(f"[ost python]  {ostpy['verdict']}  {ostpy.get('parsed')}")
    print(f"[plinder]     {data['verdict']}  n_systems={data.get('n_systems')}")
    print(f"[writable]    job_dir={report['writability']['job_dir_writable']}  "
          f"account_dir={report['writability']['account_dir_writable']}")
    print()
    scored = [s for s in scoring["systems"] if s.get("verdict") == "scored"]
    for s in scoring["systems"]:
        print(f"[score] {s['system_id']}: {s['verdict']} max={s.get('max_score')} "
              f"n_assigned={s.get('n_assigned')}")
    print("=" * 70)

    ok = (
        ost["verdict"] == "runs"
        and data["verdict"] == "readable"
        and len(scored) > 0
    )
    if ok:
        print("SANITY_VALIDATION: PASS")
    else:
        if not report["mounts"]["path_walk"][1]["exists"]:
            reason = "account_dir_not_bound"
        elif ost["verdict"] != "runs":
            reason = f"ost_{ost['verdict']}"
        elif data["verdict"] != "readable":
            reason = f"plinder_{data['verdict']}"
        else:
            reason = "no_system_scored"
        print(f"SANITY_VALIDATION: FAIL reason={reason}")
    print("SANITY_VALIDATION_SUMMARY: " + json.dumps({
        "account_dir_visible": report["mounts"]["path_walk"][1]["exists"],
        "ost_cli": ost["verdict"],
        "ost_python": ostpy["verdict"],
        "plinder_data": data["verdict"],
        "n_systems": data.get("n_systems"),
        "systems_scored": len(scored),
        "systems_attempted": len(scoring["systems"]),
    }))
    return ok


if __name__ == "__main__":
    # Invoked as a subprocess by src/main.py, which passes the resolved
    # config as a JSON file so this module needs no configuration framework
    # of its own.
    spec = json.loads(Path(sys.argv[1]).read_text())
    rep = run(spec["cfg"], spec["results_dir"], spec["run_id"])
    sys.exit(0 if summarize(rep) else 1)
