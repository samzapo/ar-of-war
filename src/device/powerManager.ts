interface WakeLockSentinelLike {
  released: boolean;
  release: () => Promise<void>;
  addEventListener: (type: 'release', listener: () => void) => void;
}

interface NavigatorWithWakeLock {
  wakeLock?: {
    request: (type: 'screen') => Promise<WakeLockSentinelLike>;
  };
}

export interface LifecycleCallbacks {
  onWakeLockChanged?: (active: boolean) => void;
  onHidden: () => void;
  onVisible: () => void;
}

/**
 * Keeps the smartphone screen awake via the Screen Wake Lock API while the app is foregrounded
 * (preventing players from timing out / dropping WebRTC connections mid-game), and triggers clean
 * hardware shutdown hooks (e.g., stopping the camera immediately) whenever the app is backgrounded.
 */
export class AppPowerLifecycle {
  private sentinel: WakeLockSentinelLike | null = null;
  private readonly callbacks: LifecycleCallbacks;
  private started = false;
  private hidden = false;

  private readonly handleVisibility = () => {
    if (document.visibilityState === 'hidden') {
      if (!this.hidden) {
        this.hidden = true;
        void this.releaseWakeLock();
        this.callbacks.onHidden();
      }
    } else if (document.visibilityState === 'visible') {
      const wasHidden = this.hidden;
      this.hidden = false;
      void this.requestWakeLock();
      if (wasHidden) {
        this.callbacks.onVisible();
      }
    }
  };

  private readonly handlePageHide = () => {
    if (!this.hidden) {
      this.hidden = true;
      void this.releaseWakeLock();
      this.callbacks.onHidden();
    }
  };

  private readonly handleUserGesture = () => {
    if (!this.hidden && (!this.sentinel || this.sentinel.released)) {
      void this.requestWakeLock();
    }
  };

  constructor(callbacks: LifecycleCallbacks) {
    this.callbacks = callbacks;
  }

  get isWakeLockActive(): boolean {
    return this.sentinel !== null && !this.sentinel.released;
  }

  start(): void {
    if (this.started || typeof document === 'undefined' || typeof window === 'undefined') return;
    this.started = true;
    this.hidden = document.visibilityState === 'hidden';

    document.addEventListener('visibilitychange', this.handleVisibility);
    window.addEventListener('pagehide', this.handlePageHide);
    window.addEventListener('beforeunload', this.handlePageHide);
    window.addEventListener('pointerdown', this.handleUserGesture, { passive: true });
    window.addEventListener('keydown', this.handleUserGesture, { passive: true });

    if (!this.hidden) {
      void this.requestWakeLock();
    }
  }

  async requestWakeLock(): Promise<boolean> {
    if (typeof navigator === 'undefined') return false;
    const wl = (navigator as unknown as NavigatorWithWakeLock).wakeLock;
    if (!wl) return false;
    if (this.sentinel && !this.sentinel.released) return true;

    try {
      const sentinel = await wl.request('screen');
      this.sentinel = sentinel;
      sentinel.addEventListener('release', () => {
        if (this.sentinel === sentinel) {
          this.sentinel = null;
        }
        this.callbacks.onWakeLockChanged?.(false);
      });
      this.callbacks.onWakeLockChanged?.(true);
      return true;
    } catch {
      // Some mobile browsers require an active user gesture; handleUserGesture will retry cleanly.
      this.callbacks.onWakeLockChanged?.(false);
      return false;
    }
  }

  async releaseWakeLock(): Promise<void> {
    if (!this.sentinel) return;
    const s = this.sentinel;
    this.sentinel = null;
    try {
      await s.release();
    } catch {
      // Already released by OS.
    }
    this.callbacks.onWakeLockChanged?.(false);
  }

  dispose(): void {
    if (!this.started) return;
    this.started = false;
    document.removeEventListener('visibilitychange', this.handleVisibility);
    window.removeEventListener('pagehide', this.handlePageHide);
    window.removeEventListener('beforeunload', this.handlePageHide);
    window.removeEventListener('pointerdown', this.handleUserGesture);
    window.removeEventListener('keydown', this.handleUserGesture);
    void this.releaseWakeLock();
  }
}
