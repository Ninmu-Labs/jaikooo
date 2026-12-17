# Security Policy

`jaikooo` is developed by **Ninmu Labs** (London, UK).

## Supported Versions

Security fixes are provided on the latest commit of `main` and the latest tagged release.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities (such as memory corruption in GGUF/`.jko`/image/HTTP parsers, sandbox escapes, or GPU memory safety bugs).

Instead, report vulnerabilities privately to **sovereign.ai@jaik.ooo** with:
- A concise description of the issue and affected component (`gguf.c`, `http_server.c`, `vision.c`, `hsa_kfd.c`, etc.).
- Minimal reproduction steps or a malformed input sample.

We aim to acknowledge reports within 48 hours and coordinate a fix and disclosure timeline with you.
