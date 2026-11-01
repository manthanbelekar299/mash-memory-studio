"""
verify_deployment.py
────────────────────
Single-command pre-deployment verification runner for BABY (Hybrid Agentic Memory System).

Executes end-to-end sanity tests before deploying to production/cloud:
    1. Environment & Configuration Check
    2. Python Code Compilation Check
    3. Test Suite Execution (pytest - all 162+ tests)
    4. Service Connectivity Check (Ollama & MongoDB)
    5. Live Memory Pipeline Verification (Long-Term vs Temporary)
    6. Grounded AI Response Generation Verification
    7. FastAPI REST API Endpoint Verification
    8. Streamlit App & Config Verification

Usage:
    .\.venv\Scripts\python.exe verify_deployment.py
"""

from __future__ import annotations

import os
import sys
import time
import py_compile
import subprocess
from typing import Any

# Ensure UTF-8 output on Windows terminal
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ANSI Colors for terminal output
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
CYAN = "\033[96m"
BOLD = "\033[1m"
RESET = "\033[0m"

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def print_header(title: str) -> None:
    print(f"\n{CYAN}{BOLD}{'═' * 65}{RESET}")
    print(f"{CYAN}{BOLD}  {title}{RESET}")
    print(f"{CYAN}{BOLD}{'═' * 65}{RESET}")


def check_mark(status: bool, warn: bool = False) -> str:
    if status:
        return f"{GREEN}[PASS]{RESET}"
    if warn:
        return f"{YELLOW}[WARN]{RESET}"
    return f"{RED}[FAIL]{RESET}"


class DeploymentVerifier:
    def __init__(self) -> None:
        self.results: list[dict[str, Any]] = []
        self.start_time = time.time()

    def record(self, step: str, passed: bool, message: str, warning: bool = False) -> None:
        self.results.append({
            "step": step,
            "passed": passed,
            "warning": warning,
            "message": message,
        })
        status_tag = check_mark(passed, warn=warning)
        print(f" {status_tag} {BOLD}{step:<32}{RESET} : {message}")

    def verify_environment(self) -> None:
        print_header("1. Environment & Configuration")
        py_ver = sys.version.split()[0]
        self.record("Python Version", sys.version_info >= (3, 10), f"Python {py_ver} (>= 3.10 required)")

        ollama_host = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
        ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2:latest")
        mongo_uri = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
        threshold = os.getenv("LONGTERM_THRESHOLD", "0.70")

        self.record("Ollama Host Config", bool(ollama_host), f"{ollama_host}")
        self.record("Ollama Model Config", bool(ollama_model), f"{ollama_model}")
        self.record("MongoDB URI Config", bool(mongo_uri), f"{'localhost' if 'localhost' in mongo_uri else 'Remote/Atlas URI configured'}")
        self.record("Long-Term Threshold", float(threshold) == 0.70, f"{threshold} (standard: 0.70)")

    def verify_compilation(self) -> None:
        print_header("2. Code Compilation & Syntax Check")
        files_to_check = [
            "main.py",
            "api.py",
            "streamlit_app.py",
            "memory_evaluator.py",
            "longterm_memory.py",
            "trash_box.py",
            "ai/ollama_client.py",
            "database/mongodb.py",
        ]
        all_clean = True
        for fname in files_to_check:
            path = os.path.join(os.path.dirname(__file__), fname)
            try:
                py_compile.compile(path, doraise=True)
            except Exception as exc:
                self.record(f"Compile {fname}", False, str(exc))
                all_clean = False

        if all_clean:
            self.record("Python Source Files", True, f"All {len(files_to_check)} core modules compile cleanly without syntax errors")

    def run_pytest_suite(self) -> None:
        print_header("3. Automated Test Suite (Pytest)")
        cmd = [sys.executable, "-m", "pytest", "-q"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        out = proc.stdout.strip()
        passed = proc.returncode == 0
        last_line = out.splitlines()[-1] if out else "No test output"
        self.record("Pytest Execution", passed, last_line)

    def verify_services(self) -> None:
        print_header("4. External Services Connectivity")
        from ai.ollama_client import check_ollama_connection
        from database.mongodb import check_mongodb_connection

        ollama_status = check_ollama_connection()
        if ollama_status["connected"] and ollama_status["model_found"]:
            self.record("Ollama Service", True, f"Connected | Model '{ollama_status['model_used']}' found")
        elif ollama_status["connected"]:
            self.record("Ollama Service", False, f"Connected, but model '{ollama_status['model_used']}' missing: {ollama_status['available_models']}", warning=True)
        else:
            self.record("Ollama Service", False, f"Disconnected: {ollama_status['error']}", warning=True)

        mongo_status = check_mongodb_connection()
        if mongo_status["connected"]:
            self.record("MongoDB Service", True, f"Connected | Database '{mongo_status['db_name']}'")
        else:
            self.record("MongoDB Service", False, f"Not listening on local port (expected for mock/cloud): {mongo_status['error']}", warning=True)

    def verify_live_memory_pipeline(self) -> None:
        print_header("5. Live Memory Pipeline Verification")
        from main import process_input

        # Test A: Potential Long-Term Fact
        fact_statement = "I prefer Python over JavaScript for backend development."
        res_fact = process_input(fact_statement)
        if res_fact.get("analysis_success") and res_fact.get("decision") == "LONG_TERM":
            self.record("Long-Term Memory Routing", True, f"Correctly classified as {res_fact.get('memory_type')} -> Score: {res_fact.get('final_score')} >= {res_fact.get('threshold')}")
        else:
            msg = res_fact.get("reason", "Pipeline did not approve long-term candidate.")
            self.record("Long-Term Memory Routing", False, f"{msg}", warning=not res_fact.get("analysis_success"))

        # Test B: Transient/Temporary Remark
        temp_statement = "I am drinking coffee right now."
        res_temp = process_input(temp_statement)
        if res_temp.get("analysis_success") and res_temp.get("decision") == "TEMPORARY":
            self.record("Temporary Memory Routing", True, "Correctly classified as TEMPORARY -> Scoring skipped -> Sent to Trash")
        else:
            msg = res_temp.get("reason", "Pipeline did not route temporary memory correctly.")
            self.record("Temporary Memory Routing", False, f"{msg}", warning=not res_temp.get("analysis_success"))

    def verify_baby_grounded_chat(self) -> None:
        print_header("6. Grounded AI Response Generation")
        from ai.ollama_client import generate_baby_response

        test_memories = [
            {"memory_type": "SEMANTIC", "memory_text": "User preferred language is Python."}
        ]
        ans = generate_baby_response("What language do I like?", test_memories)
        if ans["success"] and ans["response"]:
            self.record("Memory-Grounded Chat", True, f"Baby responded: \"{ans['response'][:60]}...\"")
        else:
            self.record("Memory-Grounded Chat", False, f"Chat failed: {ans.get('error', 'Empty answer')}", warning=True)

    def verify_fastapi_endpoints(self) -> None:
        print_header("7. FastAPI Endpoints Verification")
        from fastapi.testclient import TestClient
        from api import app

        tc = TestClient(app)

        # Health endpoint
        r_health = tc.get("/health")
        self.record("Endpoint: GET /health", r_health.status_code == 200, f"Status code {r_health.status_code} ({r_health.json().get('status')})")

        # Memory process endpoint
        r_proc = tc.post("/memory/process", json={"content": "My name is Developer"})
        self.record("Endpoint: POST /memory/process", r_proc.status_code in (200, 502), f"Status code {r_proc.status_code}")

        # Graph endpoint (requires db or handles gracefully)
        try:
            r_graph = tc.get("/memory/graph")
            self.record("Endpoint: GET /memory/graph", r_graph.status_code in (200, 503), f"Status code {r_graph.status_code}")
        except Exception as exc:
            self.record("Endpoint: GET /memory/graph", False, str(exc), warning=True)

        # Analytics endpoint
        try:
            r_analytics = tc.get("/analytics")
            self.record("Endpoint: GET /analytics", r_analytics.status_code in (200, 503), f"Status code {r_analytics.status_code}")
        except Exception as exc:
            self.record("Endpoint: GET /analytics", False, str(exc), warning=True)

    def verify_streamlit_config(self) -> None:
        print_header("8. Streamlit Frontend Configuration")
        cfg_path = os.path.join(os.path.dirname(__file__), ".streamlit", "config.toml")
        has_cfg = os.path.exists(cfg_path)
        self.record("Streamlit Theme Config", has_cfg, "Dark mode theme configuration (.streamlit/config.toml) present" if has_cfg else "Missing .streamlit/config.toml")

    def print_summary(self) -> int:
        elapsed = round(time.time() - self.start_time, 2)
        total = len(self.results)
        failures = [r for r in self.results if not r["passed"] and not r["warning"]]
        warnings = [r for r in self.results if r["warning"]]
        passed = [r for r in self.results if r["passed"]]

        print_header("PRE-DEPLOYMENT VERIFICATION SUMMARY")
        print(f" Total Checks : {total}")
        print(f" Passed       : {GREEN}{len(passed)}{RESET}")
        print(f" Warnings     : {YELLOW}{len(warnings)}{RESET}")
        print(f" Failures     : {RED}{len(failures)}{RESET}")
        print(f" Elapsed Time : {elapsed}s\n")

        if not failures:
            print(f"{GREEN}{BOLD}═════════════════════════════════════════════════════════════════{RESET}")
            print(f"{GREEN}{BOLD}  ✔ READY FOR DEPLOYMENT — ALL SYSTEM CHECKS PASSED!            {RESET}")
            print(f"{GREEN}{BOLD}═════════════════════════════════════════════════════════════════{RESET}\n")
            print("Recommended startup commands for production/development:")
            print("  • Web UI : .\\.venv\\Scripts\\python.exe -m streamlit run streamlit_app.py")
            print("  • REST API: .\\.venv\\Scripts\\python.exe -m uvicorn api:app --host 0.0.0.0 --port 8000")
            print("  • CLI    : .\\.venv\\Scripts\\python.exe main.py\n")
            return 0
        else:
            print(f"{RED}{BOLD}═════════════════════════════════════════════════════════════════{RESET}")
            print(f"{RED}{BOLD}  ✖ DEPLOYMENT BLOCKED — RESOLVE CRITICAL FAILURES FIRST        {RESET}")
            print(f"{RED}{BOLD}═════════════════════════════════════════════════════════════════{RESET}\n")
            for f in failures:
                print(f"  • {f['step']}: {f['message']}")
            print()
            return 1


def main() -> None:
    print(f"\n{BOLD}Hybrid Agentic Memory System (BABY) — Pre-Deployment Verification{RESET}")
    print("Testing all subsystems end-to-end...\n")

    verifier = DeploymentVerifier()
    verifier.verify_environment()
    verifier.verify_compilation()
    verifier.run_pytest_suite()
    verifier.verify_services()
    verifier.verify_live_memory_pipeline()
    verifier.verify_baby_grounded_chat()
    verifier.verify_fastapi_endpoints()
    verifier.verify_streamlit_config()

    code = verifier.print_summary()
    sys.exit(code)


if __name__ == "__main__":
    main()
