# 2026 Project Map

Last scan: 2026-12-19T06:33:10.718747+00:00 (60 files)

| Path | Language | Size | Purpose | Symbols |
| :--- | :--- | ---: | :--- | :--- |
| `.env` | env | 572 | config |  |
| `.env.example` | env | 2126 | config |  |
| `.env.local` | env | 571 | config |  |
| `.gitignore` | other | 348 | Environment files |  |
| `PROJECT_MAP.md` | markdown | 9013 | 2026 Project Map |  |
| `README.md` | markdown | 11051 | 2026 Voice AI Assistant |  |
| `data/.gitkeep` | other | 0 | data |  |
| `data/fs_audit.jsonl` | jsonl | 2846 | data |  |
| `data/memory_2026.db` | sqlite | 253952 | data |  |
| `data/memory_2026_mixhop.pt` | pytorch | 212517 | data |  |
| `data/project_map.json` | json | 21660 | data |  |
| `main.py` | python | 542 | Development entry point for the 2026 voice assistant. |  |
| `pyproject.toml` | toml | 663 | config |  |
| `requirements.txt` | text | 150 | Runtime dependencies live in pyproject.toml. Installing this file installs |  |
| `src/assistant_2026/__init__.py` | python | 89 | 2026 voice AI assistant package. |  |
| `src/assistant_2026/__main__.py` | python | 107 | Enable ``python -m assistant_2026``. |  |
| `src/assistant_2026/agent.py` | python | 9535 | LiveKit agent runtime for the 2026 voice assistant. | Agent2026, session_2026, main |
| `src/assistant_2026/config.py` | python | 6867 | Runtime configuration and environment loading for 2026. | reload_env |
| `src/assistant_2026/fs/__init__.py` | python | 354 | Repository self-management filesystem & project map package. |  |
| `src/assistant_2026/fs/project_map.py` | python | 14109 | Project map scanner, AST symbol index, and prompt-budget block renderer. | FileEntry, scan_single_file, ProjectMap |
| `src/assistant_2026/fs/repofs.py` | python | 39114 | Safe, audited, backup-before-change filesystem abstraction rooted at PROJECT_ROOT. | RepoFSError, RepoPathError, mask_text_secrets, RepoFS |
| `src/assistant_2026/healing.py` | python | 47580 | Self-healing integration loop, error classification, probes, and watchdog. | BypassHealing, is_integration_configured, in_healing_guard, healing_guard, get_active_runtime, set_active_runtime, redact_secrets, redact_and_truncate |
| `src/assistant_2026/instructions.py` | python | 6747 | Fixed persona and system-prompt composition for 2026. | compose_instructions |
| `src/assistant_2026/logging_setup.py` | python | 5389 | Centralized rotating file logging for 2026 (errors, outputs, healing, session). | RedactingFormatter, _PrefixFilter, configure_logging, close_logging, log_command_output |
| `src/assistant_2026/memory/__init__.py` | python | 363 | Persistent memory and relational graph support for 2026. |  |
| `src/assistant_2026/memory/graph_gnn.py` | python | 20890 | Modern PyTorch / PyG inductive MixHop & N-GCN engine for 2026's relational memory. | encode_text_vector, encode_node_features, NGCNScaleLayer, InductiveMixHopNGCN, GraphRankResult, RelationalGraphEngine |
| `src/assistant_2026/memory/manager.py` | python | 60013 | Core memory engine for 2026: capture, storage, consolidation, and retrieval. | MemoryManager |
| `src/assistant_2026/memory/permanent.py` | python | 3959 | Code-backed permanent memory support for 2026. | permanent_root, directory_inventory, permanent_facts, render_block |
| `src/assistant_2026/memory/transcript_hook.py` | python | 4012 | Capture both sides of a Gemini Live conversation for 2026's memory. | TranscriptHook |
| `src/assistant_2026/prompt_budget.py` | python | 2820 | System-prompt budgeting. | compose_instructions |
| `src/assistant_2026/tool_builder/__init__.py` | python | 1975 | Voice-requested plugin tool builder package (off by default). |  |
| `src/assistant_2026/tool_builder/approval.py` | python | 4633 | Explicit on-screen/CLI approval channel for candidate plugins. | ApprovalError, render_review_bundle, approve_job, reject_job, main |
| `src/assistant_2026/tool_builder/builder.py` | python | 10199 | Bounded generate -> scan -> sandbox test -> verify orchestrator. | run_job |
| `src/assistant_2026/tool_builder/codegen.py` | python | 6300 | Code-generation model abstraction for Path B custom Python plugins. | CodeModelNotConfiguredError, CodeModelError, GeneratedTool, CodeModelClient, NvidiaCodeModelClient, FakeCodeModelClient |
| `src/assistant_2026/tool_builder/jobs.py` | python | 6231 | Persistent JSON job tracking for voice-requested tool builds. | validate_job_id, ToolJob, JobStore |
| `src/assistant_2026/tool_builder/loader.py` | python | 6537 | Startup plugin loader with SHA-256 verification and sandboxed health probes. | LoadedPlugin, load_approved_plugins, quarantine_plugin_job |
| `src/assistant_2026/tool_builder/notify.py` | python | 4731 | Deduplicated build status notifications (live voice or startup JSONL queue). | ToolNotifier |
| `src/assistant_2026/tool_builder/registry.py` | python | 5531 | Plugin storage & single safe_write() path-confinement helper. | UnsafePathError, safe_write, write_plugin_bundle, read_plugin_files, compute_plugin_hash, prepare_local_tool_branch |
| `src/assistant_2026/tool_builder/sandbox.py` | python | 9101 | Subprocess sandbox execution for untrusted/candidate plugin tools. | SandboxResult, run_in_sandbox, run_sandbox_tests, run_sandbox_smoke, run_plugin_probe, run_plugin_call_in_sandbox |
| `src/assistant_2026/tool_builder/scanner.py` | python | 5774 | AST static security scanner for Path B custom generated plugin code. | ScanFinding, ScanResult, scan_source |
| `src/assistant_2026/tool_builder/spec.py` | python | 5549 | Strict tool specification validation and prompt-injection guards. | SpecValidationError, normalize_domain, ToolSpec, validate_spec |
| `src/assistant_2026/tool_builder/templates.py` | python | 6476 | Path A default: generic pre-written ``http_get_json`` plugin template & executor. | build_target_url, execute_http_get_json, build_template_plugin_files |
| `src/assistant_2026/tool_builder/triage.py` | python | 8922 | NVIDIA SystemOne triage and permission checks for tool requests. | TriageResult, triage_spec |
| `src/assistant_2026/tools/__init__.py` | python | 492 | Tools exposed to the 2026 voice agent. |  |
| `src/assistant_2026/tools/files.py` | python | 24000 | Full-authority repository filesystem tool for 2026 with verification safety net. | get_runtime_project_map, set_runtime_project_map, pop_pending_fs_notices, default_verify_python_change, FilesToolExecutor, tool:files |
| `src/assistant_2026/tools/github.py` | python | 49527 | Full-access GitHub account & project-push tool for 2026. | GitHubError, GitHubConfig, GitHubClient, tool:github |
| `src/assistant_2026/tools/health.py` | python | 3745 | Live on-demand system health check tool for 2026. | run_system_health, tool:system_health |
| `src/assistant_2026/tools/nvidia.py` | python | 10267 | On-demand NVIDIA SystemOne decision tool for Gemini (2026). | NvidiaClient, format_nvidia_result, _NvidiaQueryError, tool:consult_nvidia |
| `src/assistant_2026/tools/tool_builder_tools.py` | python | 6947 | Gemini function tools for requesting, building, and checking plugin tools. | get_background_build_tasks, cancel_pending_build_tasks, tool:request_new_tool, tool:confirm_tool_spec, tool:tool_job_status, tool:list_tools |
| `src/assistant_2026/tools/web.py` | python | 31068 | 100% free internet access tool for 2026 (search, read, browse_js, REST, sidecar). | WebError, _ReadableHtmlParser, validate_public_url, WebClient, tool:web |
| `tests/__init__.py` | python | 1 | test file |  |
| `tests/test_fs.py` | python | 22386 | Offline unit tests for RepoFS, ProjectMap, files tool, self-edits, and probe_fs. | RepoFSAndProjectMapTests |
| `tests/test_github_tool.py` | python | 8253 | Hermetic tests for the GitHub account & project-upload tool. | GitHubConfigTests, GitHubClientTests |
| `tests/test_healing.py` | python | 30789 | Offline unit tests for the self-healing integration loop. | _TransientHttpError, _FakeHttpResponse, _FakeHttpSession, HealingLoopTests |
| `tests/test_logging.py` | python | 4303 | Offline tests for separate rotating file logging and the `files(action='logs')` viewer. | RotatingLoggingTests |
| `tests/test_memory.py` | python | 8792 | Hermetic tests for 2026's persistent memory system. | _FakeSession, MemoryLifecycleAndConsolidationTests, TranscriptHookTests, PermanentAndBudgetTests |
| `tests/test_mixhop_memory.py` | python | 8134 | Hermetic tests for the inductive PyG MixHop + N-GCN relational memory system. | MixHopModelUnitTests, RelationalSQLiteMemoryTests |
| `tests/test_nvidia_tool.py` | python | 5348 | Hermetic tests for the on-demand NVIDIA consultation tool. | _FakeHttpResponse, _FakeHttpSession, NvidiaToolTests |
| `tests/test_tool_builder.py` | python | 16996 | Offline tests for the voice-requested tool_builder package & startup plugin loader. | ToolBuilderTests |
| `tests/test_web.py` | python | 11707 | Offline unit tests for the 100% free `web` internet tool and `probe_web`. | _FakeContent, _FakeWebResponse, _FakeWebSession, WebToolTests |
