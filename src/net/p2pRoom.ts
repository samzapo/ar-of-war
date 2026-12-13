import { joinRoom, Room, TurnServerConfig } from 'trystero';
import { normalizeSiteStateToBattlefieldOrigin } from '../board/boardConfig';
import { normalizeGlbArrayBuffer } from '../storage/localStore';
import {
  LocalizationRequest,
  LocalizationResult,
  LocalizedFrameSnapshot,
  PlacedUnit,
  RemoteScanRequest,
  RemoteScanResult,
  SiteState,
  TerrainPiece,
  UnitAssetMeta,
} from '../types/game';

export type PeerRole = 'player' | 'compute-peer';

export interface PeerPresence {
  peerId: string;
  siteId: string;
  siteName: string;
  playerId?: string;
  playerName?: string;
  role: PeerRole;
  colorHex: string;
  webgpu: boolean;
}

export interface RoomCallbacks {
  onPeersChanged: (peers: PeerPresence[]) => void;
  onRemoteSiteState: (state: SiteState, peerId: string) => void;
  onRemoteLocalizedFrame?: (frame: LocalizedFrameSnapshot, peerId: string) => void;
  onGlbReceived: (hash: string, buffer: ArrayBuffer, peerId: string) => void;
  onGlbRequested: (hash: string) => Promise<ArrayBuffer | null>;
  onComputeRequest?: (req: LocalizationRequest, peerId: string) => Promise<LocalizationResult>;
  onScanComputeRequest?: (req: RemoteScanRequest, peerId: string) => Promise<RemoteScanResult>;
  onStatusLog?: (msg: string) => void;
}

const APP_ID = 'ar-of-war-tabletop-v1';

/** Returns the logical player/side key for a site (allowing >1 devices to share one player side). */
export function getEffectivePlayerId(entity: { siteId: string; playerId?: string | null }): string {
  const pid = entity.playerId?.trim();
  return pid && pid.length > 0 ? pid : entity.siteId;
}

function mergeTombstoneMaps(sites: readonly SiteState[]): Record<string, number> {
  const out: Record<string, number> = {};
  for (const s of sites) {
    if (!s.tombstones) continue;
    for (const [id, ts] of Object.entries(s.tombstones)) {
      if (Number.isFinite(ts) && ts > (out[id] ?? 0)) {
        out[id] = ts;
      }
    }
  }
  return out;
}

function mergeEntitiesLww<T extends { id: string; updatedAt?: number }>(
  sites: readonly SiteState[],
  pick: (s: SiteState) => readonly T[],
  tombstones: Readonly<Record<string, number>>,
  transform?: (item: T, site: SiteState) => T,
): T[] {
  const byId = new Map<string, { item: T; ts: number }>();
  for (const site of sites) {
    for (const raw of pick(site)) {
      const ts = raw.updatedAt ?? site.updatedAt ?? 0;
      const deadAt = tombstones[raw.id];
      if (deadAt !== undefined && deadAt >= ts) continue;
      const prev = byId.get(raw.id);
      if (!prev || ts > prev.ts) {
        const nextItem = transform ? transform(raw, site) : { ...raw };
        if (nextItem.updatedAt === undefined) {
          nextItem.updatedAt = ts;
        }
        byId.set(raw.id, { item: nextItem, ts });
      }
    }
  }
  return Array.from(byId.values()).map((entry) => entry.item);
}

function collapseSamePlayerSites(primary: SiteState, siblings: readonly SiteState[]): SiteState {
  if (siblings.length === 1) return primary;
  const tombstones = mergeTombstoneMaps(siblings);
  const newestByMeta = siblings.reduce((best, s) => (s.updatedAt > best.updatedAt ? s : best), primary);
  const primaryColor = newestByMeta.colorHex || primary.colorHex;
  const primaryPlayerName = newestByMeta.playerName ?? primary.playerName;
  const mergedUnits = mergeEntitiesLww<PlacedUnit>(
    siblings,
    (s) => s.units,
    tombstones,
    (u) => ({ ...u, siteId: primary.siteId, colorHex: u.colorHex || primaryColor }),
  );
  const mergedTerrain = mergeEntitiesLww<TerrainPiece>(
    siblings,
    (s) => s.terrain,
    tombstones,
    (t) => ({ ...t, siteId: primary.siteId }),
  );
  const mergedAssets = mergeEntitiesLww<UnitAssetMeta>(siblings, (s) => s.assets, tombstones);
  const pendingScans = siblings.flatMap((s) => s.pendingScans ?? []);
  const latestUpdatedAt = siblings.reduce((mx, s) => Math.max(mx, s.updatedAt), primary.updatedAt);

  return {
    ...primary,
    playerName: primaryPlayerName,
    colorHex: primaryColor,
    terrain: mergedTerrain,
    units: mergedUnits,
    assets: mergedAssets,
    tombstones: Object.keys(tombstones).length > 0 ? tombstones : undefined,
    pendingScans: pendingScans.length > 0 ? pendingScans : undefined,
    updatedAt: latestUpdatedAt,
  };
}

/**
 * Merges incoming updates from a sibling device belonging to the same logical `playerId`
 * directly into `localState` using conflict-free LWW timestamps and tombstones.
 */
export function syncPlayerSideInventory(
  localState: SiteState,
  remoteState: SiteState,
): { changed: boolean; adoptedAssets: UnitAssetMeta[] } {
  if (getEffectivePlayerId(localState) !== getEffectivePlayerId(remoteState)) {
    return { changed: false, adoptedAssets: [] };
  }
  const normalizedRemote = normalizeSiteStateToBattlefieldOrigin(remoteState);
  const prevAssetIds = new Set(localState.assets.map((a) => a.id));
  const prevUnitJson = JSON.stringify(localState.units);
  const prevTerrainJson = JSON.stringify(localState.terrain);
  const prevAssetsJson = JSON.stringify(localState.assets);
  const prevTombJson = JSON.stringify(localState.tombstones ?? {});

  const tombstones = mergeTombstoneMaps([localState, normalizedRemote]);
  const newerRemoteMeta = normalizedRemote.updatedAt > localState.updatedAt;
  const nextUnits = mergeEntitiesLww<PlacedUnit>(
    [localState, normalizedRemote],
    (s) => s.units,
    tombstones,
    (u) => ({ ...u, siteId: localState.siteId }),
  );
  const nextTerrain = mergeEntitiesLww<TerrainPiece>(
    [localState, normalizedRemote],
    (s) => s.terrain,
    tombstones,
    (t) => ({ ...t, siteId: localState.siteId }),
  );
  const nextAssets = mergeEntitiesLww<UnitAssetMeta>(
    [localState, normalizedRemote],
    (s) => s.assets,
    tombstones,
  );

  let changed = false;
  if (JSON.stringify(nextUnits) !== prevUnitJson) {
    localState.units = nextUnits;
    changed = true;
  }
  if (JSON.stringify(nextTerrain) !== prevTerrainJson) {
    localState.terrain = nextTerrain;
    changed = true;
  }
  if (JSON.stringify(nextAssets) !== prevAssetsJson) {
    localState.assets = nextAssets;
    changed = true;
  }
  const nextTombJson = JSON.stringify(tombstones);
  if (nextTombJson !== prevTombJson && Object.keys(tombstones).length > 0) {
    localState.tombstones = tombstones;
    changed = true;
  }
  if (newerRemoteMeta) {
    if (normalizedRemote.playerName && normalizedRemote.playerName !== localState.playerName) {
      localState.playerName = normalizedRemote.playerName;
      changed = true;
    }
    if (normalizedRemote.colorHex && normalizedRemote.colorHex !== localState.colorHex) {
      localState.colorHex = normalizedRemote.colorHex;
      changed = true;
    }
  }
  if (changed) {
    localState.updatedAt = Math.max(localState.updatedAt, normalizedRemote.updatedAt);
  }
  const adoptedAssets = nextAssets.filter((a) => !prevAssetIds.has(a.id));
  return { changed, adoptedAssets };
}

/**
 * Merges per-site authoritative states into a deterministic sorted list (local player first).
 * Independent sites produce separate sides, while multiple signed-in sites sharing the same
 * `playerId` merge conflict-free into one shared army side.
 */
export function mergeSiteStates(
  localState: SiteState,
  remoteStates: ReadonlyMap<string, SiteState>,
): SiteState[] {
  const bySite = new Map<string, SiteState>();
  const normLocal = normalizeSiteStateToBattlefieldOrigin(localState);
  bySite.set(normLocal.siteId, normLocal);
  for (const [siteId, state] of remoteStates.entries()) {
    if (siteId === normLocal.siteId) continue;
    const prev = bySite.get(siteId);
    if (!prev || state.updatedAt >= prev.updatedAt) {
      bySite.set(siteId, normalizeSiteStateToBattlefieldOrigin(state));
    }
  }

  // Group all connected devices/sites by effective playerId so >1 sites can share 1 player side.
  const localPlayerKey = getEffectivePlayerId(normLocal);
  const byPlayer = new Map<string, SiteState[]>();
  for (const s of bySite.values()) {
    const pKey = getEffectivePlayerId(s);
    const arr = byPlayer.get(pKey) ?? [];
    arr.push(s);
    byPlayer.set(pKey, arr);
  }

  const collapsed: SiteState[] = [];
  for (const [pKey, group] of byPlayer.entries()) {
    const primary =
      pKey === localPlayerKey
        ? normLocal
        : group.reduce((best, s) => (s.updatedAt > best.updatedAt ? s : best), group[0]);
    const ordered = [primary, ...group.filter((s) => s.siteId !== primary.siteId)];
    collapsed.push(collapseSamePlayerSites(primary, ordered));
  }

  return collapsed.sort((a, b) => {
    const aLocal = getEffectivePlayerId(a) === localPlayerKey;
    const bLocal = getEffectivePlayerId(b) === localPlayerKey;
    if (aLocal && !bLocal) return -1;
    if (!aLocal && bLocal) return 1;
    const labelA = a.playerName || a.siteName;
    const labelB = b.playerName || b.siteName;
    return labelA.localeCompare(labelB);
  });
}

/**
 * Serverless WebRTC P2P room coordinator backed by Trystero (Nostr relay signaling).
 * Zero persistent backend server required: runs directly from static GitHub Pages.
 */
export class P2pBattleRoom {
  private room: Room | null = null;
  private readonly peers = new Map<string, PeerPresence>();
  private localPresence: PeerPresence | null = null;
  private latestLocalState: SiteState | null = null;
  private latestLocalFrame: LocalizedFrameSnapshot | null = null;
  private callbacks: RoomCallbacks;

  private sendPresenceAction: ((p: PeerPresence, target?: string) => Promise<void>) | null = null;
  private sendStateAction: ((s: SiteState, target?: string) => Promise<void>) | null = null;
  private sendLocFrameAction: ((f: string, target?: string) => Promise<void>) | null = null;
  private requestGlbAction: ((hash: string, targetPeerId: string) => Promise<ArrayBuffer | null>) | null = null;
  private requestComputeAction:
    | ((req: LocalizationRequest, targetPeerId: string) => Promise<LocalizationResult>)
    | null = null;
  private requestScanComputeAction:
    | ((req: RemoteScanRequest, targetPeerId: string) => Promise<RemoteScanResult>)
    | null = null;

  constructor(callbacks: RoomCallbacks) {
    this.callbacks = callbacks;
  }

  get isConnected(): boolean {
    return this.room !== null;
  }

  getPeers(): PeerPresence[] {
    return Array.from(this.peers.values());
  }

  getComputePeers(): PeerPresence[] {
    return this.getPeers().filter((p) => p.role === 'compute-peer');
  }

  async connect(
    roomCode: string,
    localPresence: Omit<PeerPresence, 'peerId'>,
    initialState: SiteState,
    options: { password?: string; turnConfig?: TurnServerConfig[] } = {},
  ): Promise<void> {
    await this.disconnect();

    this.latestLocalState = initialState;
    const cleanRoom = roomCode.trim().toLowerCase().replace(/[^a-z0-9-_]/g, '-') || 'sector-40k';

    this.callbacks.onStatusLog?.(`Joining P2P room "${cleanRoom}" via decentralized Nostr signaling...`);

    const room = joinRoom(
      {
        appId: APP_ID,
        password: options.password || undefined,
        turnConfig: options.turnConfig && options.turnConfig.length > 0 ? options.turnConfig : undefined,
        maxReceiveBytes: 64 * 1024 * 1024,
      },
      cleanRoom,
    );
    this.room = room;

    const selfInfo = await room.getSelf();
    this.localPresence = { ...localPresence, peerId: selfInfo.peerId };

    // 1. Presence channel (player vs compute-peer announcement).
    const presenceAct = room.makeAction<string>('presence');
    this.sendPresenceAction = async (p, target) => {
      await presenceAct.send(JSON.stringify(p), target ? { target } : undefined);
    };
    presenceAct.onMessage((raw, ctx) => {
      try {
        const info = JSON.parse(raw) as PeerPresence;
        this.peers.set(ctx.peerId, { ...info, peerId: ctx.peerId });
        this.callbacks.onPeersChanged(this.getPeers());
      } catch {
        // Ignore malformed messages.
      }
    });

    // 2. SiteState sync channel (JSON string to stay agnostic to optional fields).
    const stateAct = room.makeAction<string>('site-state');
    this.sendStateAction = async (s, target) => {
      await stateAct.send(JSON.stringify(s), target ? { target } : undefined);
    };
    stateAct.onMessage((raw, ctx) => {
      try {
        const state = normalizeSiteStateToBattlefieldOrigin(JSON.parse(raw) as SiteState);
        this.callbacks.onRemoteSiteState(state, ctx.peerId);
      } catch {
        // Ignore malformed payloads.
      }
    });

    // 3. Binary GLB asset request/response over WebRTC DataChannels.
    const glbAct = room.makeAction<string, ArrayBuffer | Uint8Array>('glb-fetch', { kind: 'request' });
    this.requestGlbAction = async (hash, targetPeerId) => {
      try {
        const raw = await glbAct.request(hash, { target: targetPeerId, timeoutMs: 30000 });
        if (!raw || raw.byteLength === 0) return null;
        const cleanBuf = normalizeGlbArrayBuffer(raw);
        this.callbacks.onGlbReceived(hash, cleanBuf, targetPeerId);
        return cleanBuf;
      } catch {
        return null;
      }
    };
    glbAct.onRequest(async (hash) => {
      const blob = await this.callbacks.onGlbRequested(hash);
      return blob ? normalizeGlbArrayBuffer(blob) : new ArrayBuffer(0);
    });

    // 4. Desktop Compute Peer localization RPC (phone sends sweep frames, desktop returns poses).
    const computeAct = room.makeAction<string, string>('compute-localize', { kind: 'request' });
    this.requestComputeAction = async (req, targetPeerId) => {
      const resp = await computeAct.request(JSON.stringify(req), {
        target: targetPeerId,
        timeoutMs: 90000,
      });
      return JSON.parse(resp) as LocalizationResult;
    };
    computeAct.onRequest(async (raw, ctx) => {
      if (!this.callbacks.onComputeRequest) {
        throw new Error('This peer is not configured as a Compute Peer.');
      }
      const req = JSON.parse(raw) as LocalizationRequest;
      const result = await this.callbacks.onComputeRequest(req, ctx.peerId);
      return JSON.stringify(result);
    });

    // 4b. Desktop Compute Peer 3D Orbit Scan reconstruction RPC (phone sends orbit views, desktop returns .glb).
    const scanComputeAct = room.makeAction<string, string>('compute-scan', { kind: 'request' });
    this.requestScanComputeAction = async (req, targetPeerId) => {
      const resp = await scanComputeAct.request(JSON.stringify(req), {
        target: targetPeerId,
        timeoutMs: 120_000,
      });
      return JSON.parse(resp) as RemoteScanResult;
    };
    scanComputeAct.onRequest(async (raw, ctx) => {
      if (!this.callbacks.onScanComputeRequest) {
        throw new Error('This peer is not configured as a Scan Compute Peer.');
      }
      const req = JSON.parse(raw) as RemoteScanRequest;
      const result = await this.callbacks.onScanComputeRequest(req, ctx.peerId);
      return JSON.stringify(result);
    });

    // 5. Well-localized camera snapshot channel (for viewing opponent/team localized angles).
    const locFrameAct = room.makeAction<string>('loc-frame');
    this.sendLocFrameAction = async (raw, target) => {
      await locFrameAct.send(raw, target ? { target } : undefined);
    };
    locFrameAct.onMessage((raw, ctx) => {
      try {
        const frame = JSON.parse(raw) as LocalizedFrameSnapshot;
        this.callbacks.onRemoteLocalizedFrame?.(frame, ctx.peerId);
      } catch {
        // Ignore malformed frame payloads.
      }
    });

    room.onPeerJoin(({ peerId }) => {
      this.callbacks.onStatusLog?.(`Peer connected: ${peerId.slice(0, 8)}...`);
      if (this.localPresence) {
        void this.sendPresenceAction?.(this.localPresence, peerId);
      }
      if (this.latestLocalState) {
        void this.sendStateAction?.(this.latestLocalState, peerId);
      }
      if (this.latestLocalFrame) {
        void this.sendLocFrameAction?.(JSON.stringify(this.latestLocalFrame), peerId);
      }
    });

    room.onPeerLeave(({ peerId }) => {
      const removed = this.peers.get(peerId);
      this.peers.delete(peerId);
      this.callbacks.onPeersChanged(this.getPeers());
      this.callbacks.onStatusLog?.(`Peer left: ${removed?.siteName ?? peerId.slice(0, 8)}`);
    });

    room.onError((err) => {
      this.callbacks.onStatusLog?.(`P2P notice (${err.code}): ${err.message}`);
    });

    await room.ready;
    this.callbacks.onStatusLog?.(`P2P room "${cleanRoom}" live — share the URL to invite 1–3 remote tables or a Desktop Compute Peer.`);
  }

  async broadcastLocalState(state: SiteState): Promise<void> {
    this.latestLocalState = state;
    if (!this.sendStateAction) return;
    try {
      await this.sendStateAction(state);
    } catch {
      // Peers may not be joined yet; state is pushed automatically onPeerJoin.
    }
  }

  async broadcastLocalizedFrame(frame: LocalizedFrameSnapshot | null): Promise<void> {
    this.latestLocalFrame = frame;
    if (!frame || !this.sendLocFrameAction) return;
    try {
      await this.sendLocFrameAction(JSON.stringify(frame));
    } catch {
      // Peers receive latestLocalFrame automatically onPeerJoin.
    }
  }

  async updateLocalPresence(patch: Partial<Omit<PeerPresence, 'peerId'>>): Promise<void> {
    if (!this.localPresence) return;
    this.localPresence = { ...this.localPresence, ...patch };
    await this.sendPresenceAction?.(this.localPresence);
  }

  async fetchGlbFromPeer(hash: string, peerId: string): Promise<ArrayBuffer | null> {
    if (!this.requestGlbAction) return null;
    return this.requestGlbAction(hash, peerId);
  }

  async runRemoteCompute(req: LocalizationRequest, computePeerId: string): Promise<LocalizationResult> {
    if (!this.requestComputeAction) {
      throw new Error('Not connected to a P2P room.');
    }
    return this.requestComputeAction(req, computePeerId);
  }

  async runRemoteScanCompute(req: RemoteScanRequest, computePeerId: string): Promise<RemoteScanResult> {
    if (!this.requestScanComputeAction) {
      throw new Error('Not connected to a P2P room.');
    }
    return this.requestScanComputeAction(req, computePeerId);
  }

  async disconnect(): Promise<void> {
    if (this.room) {
      await this.room.leave();
      this.room = null;
    }
    this.peers.clear();
    this.sendPresenceAction = null;
    this.sendStateAction = null;
    this.sendLocFrameAction = null;
    this.requestGlbAction = null;
    this.requestComputeAction = null;
    this.requestScanComputeAction = null;
    this.callbacks.onPeersChanged([]);
  }
}

export function parseTurnConfigJson(raw: string): TurnServerConfig[] {
  const trimmed = raw.trim();
  if (!trimmed) return [];
  const parsed = JSON.parse(trimmed) as unknown;
  if (!Array.isArray(parsed)) {
    throw new Error('TURN config must be a JSON array of RTCIceServer objects.');
  }
  return parsed as TurnServerConfig[];
}
