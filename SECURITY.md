# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |

## Reporting a Vulnerability

If you discover a security vulnerability in this project, please report it
responsibly:

1. **Do not** open a public GitHub issue for security vulnerabilities
2. Email the maintainers or use GitHub's private vulnerability reporting feature
3. Include a description of the vulnerability and steps to reproduce
4. Allow reasonable time for the issue to be addressed before public disclosure

We will acknowledge receipt within 48 hours and provide an estimated timeline
for a fix.

## Scope

This is a physics simulation library. Security concerns primarily involve:

- Denial of service via crafted scene files (extremely large allocations, infinite loops)
- Unsafe code (this project currently uses no `unsafe` blocks)
- Dependency vulnerabilities

## Best Practices

- Run `cargo audit` periodically to check for known vulnerabilities in dependencies
- Scene files from untrusted sources should be validated before loading
