import { joinRoom, Room, TurnServerConfig } from 'trystero';
import { normalizeSiteStateToBattlefieldOrigin } from '../board/boardConfig';
import { normalizeGlbArrayBuffer } from '../storage/localStore';
import {
  LocalizationRequest,
  LocalizationResult,
  LocalizedFrameSnapshot,
  SiteState,
} from '../types/game';

export type PeerRole = 'player' | 'compute-peer';

export interface PeerPresence {
  peerId: string;
  siteId: string;
  siteName: string;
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
  onStatusLog?: (msg: string) => void;
}

const APP_ID = 'ar-of-war-tabletop-v1';

/**
 * Merges per-site authoritative states into a deterministic sorted list (local site first).
 * Because each physical table owns only its own `siteId`, merges are conflict-free.
 */
export function mergeSiteStates(
  localState: SiteState,
  remoteStates: ReadonlyMap<string, SiteState>,
): SiteState[] {
  const merged = new Map<string, SiteState>();
  merged.set(localState.siteId, normalizeSiteStateToBattlefieldOrigin(localState));
  for (const [siteId, state] of remoteStates.entries()) {
    if (siteId === localState.siteId) continue;
    const prev = merged.get(siteId);
    if (!prev || state.updatedAt >= prev.updatedAt) {
      merged.set(siteId, normalizeSiteStateToBattlefieldOrigin(state));
    }
  }
  return Array.from(merged.values()).sort((a, b) => {
    if (a.siteId === localState.siteId) return -1;
    if (b.siteId === localState.siteId) return 1;
    return a.siteName.localeCompare(b.siteName);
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
