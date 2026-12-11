# AR of War

Zero-server, peer-to-peer WebGPU Augmented Reality tabletop for playing **Warhammer 40k** remotely across 2–4 physical tables.

Each location plays on a calibrated grid mat with its own static physical terrain and upright miniatures. **AR of War** merges every location's terrain and armies into a single shared 3D battlefield—using your local physical terrain as an invisible AR depth occluder so remote armies walk behind and hide behind your real plastic ruins.

## Key Architecture Highlights

- **Static GitHub Pages Hosting (Zero Persistent Server):** Connects 2–4 phones directly over **WebRTC DataChannels** using [Trystero](https://trystero.dev) (encrypted Nostr relay signaling). Each site is the sole authoritative owner of its own terrain and units, persisted locally in **IndexedDB** and synced automatically on join/reconnect (including chunked binary `.glb` mesh transfers).
- **Single-Tag Anchor + Visual Feature SLAM:** Point your phone briefly at **one** printed `tag36h11` anchor (`#0` on the 6-foot cutting mat or `#20` on the 1-page desk sheet) to lock exact metric scale and origin; a pure-TypeScript 3-level pyramidal KLT optical flow + 2-view 3D landmark triangulation + RANSAC `SE(3)` visual SLAM tracker follows the rest of the cutting mat and static terrain across both **iOS Safari** and **Android Chrome** (with optional 16-tag perimeter presets too).
- **Oriented Marker Placement & Millimeter Spacing:** The 3D virtual table view and printable tag sheets show bold oriented **`▲ #ID`** placement badges and center-to-center **`mm`** spacing lines so players can place markers accurately without guessing tag orientation.
- **Built-In 360° Fiducial Orbit Scanner (Units & Terrain → `.glb`):** Stand a Warhammer mini or terrain ruin next to your anchor fiducial (or on the built-in 1-page printable **360° Scan Coaster**), walk your phone around it while the 12-sector ring captures views automatically, and carve a watertight, vertex-colored, metric `.glb` mesh right in the browser (with auto-extracted elevated terrain floors and instant P2P sharing).
- **Desktop GPU First → Phone WebGPU Later (One Toggle):** Open the exact same GitHub Pages URL on a desktop GPU browser tab and set **Device Role → Desktop GPU Compute Peer**. Phones in the same P2P room automatically offload multi-view sweep localization over WebRTC (no TLS certificates or backend server needed), or run the exact same pipeline locally on phone **WebGPU** (`@huggingface/transformers` `DINOv2-ViT-S/14` + multi-view vertical-column space carving onto terrain support planes).
- **Warhammer 40k Tabletop Tools:**
  - Exact presets for a **44×60" Strike Force** battlefield centered on a **70×46" (48×72") cutting mat**, full **46×70" classic mat**, and a **1-page 10×7" US Letter / A4 Desk Test Mat**
  - Built-in **100% scale printable AprilTag sheet generator** with a 100 mm verification bar
  - Standardized Citadel round/oval/hull bases, 1" Engagement Range rings, 2" Unit Coherency rings, and **3D Tape Measure + True Line-of-Sight (LoS)** terrain raycasting

## Quick Start (2-Minute Desk Test)

1. Open the app (locally via `npm run dev` or on GitHub Pages).
2. In **Board & AR**, select **Desk Test Mat (10×7" — Single US Letter / A4 Sheet)** and click **Open 100% Scale Printable Tag Sheet**.
3. Print at **100% / Actual Size** (verify the 100 mm scale bar).
4. Open the same room invite link (`#room=sector-40k`) on two phones (or a phone + desktop).
5. Tap **Live AR**, point at the printed sheet, and watch remote terrain & armies lock onto the grid in 3D.
6. To test miniature localization: tap **1. Baseline** over empty terrain, place 1–3 upright Warhammer minis on the mat, and tap **2. Sync Sweep** while panning slowly for 2 seconds.

## Local Development

```bash
npm install
npm test
npm run dev
```

Build for GitHub Pages (`base: '/ar-of-war/'`):

```bash
npm run build
```

## Notes on P2P Across Cellular Networks

Direct P2P WebRTC works out of the box over most home Wi-Fi networks using public STUN servers. If two players are behind strict symmetric 5G/cellular NATs, expand **Optional TURN Relay** in the **P2P Room** tab and paste free-tier TURN credentials (e.g., Cloudflare Calls or Metered.ca)—still with zero custom server code to host.
