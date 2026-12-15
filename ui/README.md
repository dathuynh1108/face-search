# Web UI

The planned React, TypeScript and Vite service provides a live local webcam preview, three matching modes and a gallery. **Add photos** lets the operator create a profile or append reference images even when camera access is unavailable.

The UI owns capture, consent prompts and presentation. The backend owns image validation, embedding and all matching decisions. Keep tokens and previews in memory. Never put query frames in persistent browser storage.

[Screen and interaction specification](../docs/ui.md) · [HTTP contract](../docs/api.md) · [Acceptance cases](../docs/validation.md)

This directory reserves the UI service boundary. Application code belongs to the implementation phase.
