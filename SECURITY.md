# Security policy

VisionForge stores API tokens for dataset hubs and exposes a local HTTP API, so
security reports are taken seriously.

## Supported versions

Only the latest published release on PyPI (`visionforge-studio`) receives
security fixes. The `development` branch carries the next release.

## Reporting a vulnerability

**Do not open a public issue or discussion for a vulnerability.**

Use GitHub's private vulnerability reporting instead:

1. Open the [Security tab](https://github.com/marcus-vreis/VisionForge/security).
2. Click **Report a vulnerability** (direct link:
   <https://github.com/marcus-vreis/VisionForge/security/advisories/new>).
3. Describe the problem, the affected version and the steps to reproduce it.

Only the maintainer can read the report. Please do not include real tokens or
credentials; redact them.

## What to expect

- Acknowledgement of the report within 7 days.
- A first assessment (accepted, needs more information or declined) within 14
  days.
- A fix released as a patch version once confirmed, with credit in the advisory
  unless you ask to stay anonymous.

## Scope

In scope: the `visionforge` Python package, the local API served by
`visionforge gui`, credential storage and the published Docker image.

Out of scope: vulnerabilities in third-party dependencies that are not
reachable through VisionForge (report those upstream), and a GUI server that
you deliberately exposed to an untrusted network with `--host 0.0.0.0` (see
`docs/gui/tokens.md` for the exposure warning). Server mode has its own
section below.

## Server mode (experimental)

`visionforge gui --server` serves several people from one machine
([`docs/gui/servidor.md`](docs/gui/servidor.md), ADR-212 and ADR-274). It is
experimental, for a **known group** (a lab, a class), and outside the criteria
for `1.0.0`. It is not meant for unknown users or the open internet.

In scope: a flaw that breaks what that page says each piece guarantees. For
example, a request reaching the server without the trusted proxy, one person
reading another person's runs, queue, datasets or tokens through the API, a
route with no class, or a path escaping the person's folders.

Known limits, documented and not vulnerabilities by themselves:

- Login, passwords, two-factor and HTTPS belong to the proxy in front. The
  repository's example uses a test login provider over HTTP; no real provider
  has been exercised.
- A training runs as the same system user as the server unless the operator
  sets `VISIONFORGE_JOB_WRAPPER`, and the server cannot check that the command
  isolates. The reference bubblewrap script leaves the network and the GPU
  open; trainings inside it ran in CI on the CPU only.
- `--allow-user-code` runs code that people bring; it is only as safe as the
  operator's sandbox, and should not be turned on for people the operator does
  not trust.
- No limit of GPU, memory or running time per job; no retention of runs,
  datasets or accounts by time; no roles beyond "owner of the profile"; no
  audit log of who read or deleted what.
- Tokens are encrypted at rest only when the operator sets
  `VISIONFORGE_TOKEN_KEY`.
