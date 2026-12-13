# AR of War

**Play tabletop wargames across physical tables in real time.**

**AR of War** merges 2–4 remote physical battlefields into a single shared Augmented Reality tabletop in your browser—complete with 3D Gaussian Splat model scanning, automatic miniature localization, and real-time physical terrain occlusion.

**[Launch App →](https://samzapo.github.io/ar-of-war/)**

---

## Features

- **Shared Multi-Table AR Battlefield** — Every player's physical terrain and armies merge into one shared 3D board. Local ruins act as real-time depth occluders so remote models walk behind and take cover behind your tabletop terrain.
- **3D Gaussian Splat Scanning** — Scan your own painted miniatures and terrain directly from your phone camera into crisp, full-color `KHR_gaussian_splatting` 3D models rendered with Three.js WebGPU.
- **Automatic Miniature Localization** — Sync physical miniatures onto the shared virtual board in seconds using multi-view tracking, visual recognition, and Gaussian Splat pose alignment.
- **Zero-Server Peer-to-Peer** — Connects phones and optional desktop GPU peers directly over WebRTC, with local IndexedDB persistence for your models, armies, and retained scan data.
- **Tabletop Measurement Tools** — Built-in 3D tape measure, true line-of-sight checks over terrain, engagement and coherency range rings, and custom round/oval/hull base sizing.
