import {
  AfterViewInit,
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  inject,
  NgZone,
  OnDestroy,
  OnInit,
  PLATFORM_ID,
  signal,
  ViewChild,
} from '@angular/core';
import { CommonModule, isPlatformBrowser } from '@angular/common';
import { MatIconModule } from '@angular/material/icon';
import {
  DrawingUtils,
  FilesetResolver,
  NormalizedLandmark,
  PoseLandmarker,
} from '@mediapipe/tasks-vision';
import type {
  IAgoraRTCClient,
  ICameraVideoTrack,
  ILocalVideoTrack,
  IMicrophoneAudioTrack,
  IRemoteAudioTrack,
  IRemoteVideoTrack,
} from 'agora-rtc-sdk-ng';

interface Point2D {
  x: number;
  y: number;
  visibility?: number;
}

interface PoseQuad {
  sL: Point2D;
  sR: Point2D;
  hL: Point2D;
  hR: Point2D;
  eL?: Point2D;
  eR?: Point2D;
  wL?: Point2D;
  wR?: Point2D;
  nose?: Point2D;
  mouthL?: Point2D;
  mouthR?: Point2D;
  hipsVisible: boolean;
}

interface GarmentEndpoints {
  collarCenter: Point2D;
  neckL: Point2D;
  neckR: Point2D;
  shL: Point2D;
  shR: Point2D;
  armpitL: Point2D;
  armpitR: Point2D;
  cuffOuterL: Point2D;
  cuffInnerL: Point2D;
  cuffOuterR: Point2D;
  cuffInnerR: Point2D;
  waistL: Point2D;
  waistR: Point2D;
  hemL: Point2D;
  hemR: Point2D;
  hemMid: Point2D;
  shoulderAngle: number;
  shoulderW: number;
  torsoH: number;
  yawOffset: number;
  sleeveLAngle: number;
  sleeveLLen: number;
  sleeveRAngle: number;
  sleeveRLen: number;
}

interface BodyMeasurements {
  height: number;
  shoulder: number;
  arm: number;
  torso: number;
  legs: number;
}

const AGORA_APP_ID = '797f7f34c7004f6b875664d22987f442';
const CHANNEL_NAME = 'virtual-tryon-demo';

// Canonical garment texture space: shoulders sit at (64,46)-(176,46), hips at (64,214)-(176,214).
const CLOTH_W = 240;
const CLOTH_H = 260;
const CANON_MID_X = 120;
const CANON_TOP_Y = 46;
const CANON_SHOULDER_W = 112;
const CANON_TORSO_H = 168;

// Canonical independent sleeve texture space (shoulder cap at top, cuff at bottom).
const SLEEVE_W = 104;
const SLEEVE_H = 148;
const SEG_MASK_W = 160;
const SEG_MASK_H = 120;

@Component({
  changeDetection: ChangeDetectionStrategy.OnPush,
  selector: 'app-root',
  imports: [CommonModule, MatIconModule],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App implements OnInit, AfterViewInit, OnDestroy {
  private platformId = inject(PLATFORM_ID);
  private ngZone = inject(NgZone);

  role = signal<'seller' | 'buyer' | null>(null);
  inCall = signal(false);

  agoraClient: IAgoraRTCClient | null = null;
  rawCameraTrack: ICameraVideoTrack | null = null;
  localVideoTrack: ILocalVideoTrack | null = null;
  localAudioTrack: IMicrophoneAudioTrack | null = null;
  remoteVideoTrack: IRemoteVideoTrack | null = null;
  remoteAudioTrack: IRemoteAudioTrack | null = null;
  hasRemoteVideo = signal(false);
  showTrackingLines = signal(true);
  transferEnabled = signal(true);
  fitScale = signal(1.0);
  sellerPoseDetected = signal(false);
  buyerPoseDetected = signal(false);
  clothLiveStatus = signal('Waiting for seller body...');
  capturedClothPreviewUrl = signal<string | null>(null);

  private canvasStream: MediaStream | null = null;
  private tryOnEventSource: EventSource | null = null;
  private tokenRequiredAppIds = new Set<string>();
  private joinAttemptId = 0;

  @ViewChild('remoteVideoContainer') remoteVideoContainer?: ElementRef<HTMLDivElement>;
  @ViewChild('localVideoElement') videoElement?: ElementRef<HTMLVideoElement>;
  @ViewChild('remoteHiddenVideo') remoteHiddenVideo?: ElementRef<HTMLVideoElement>;
  @ViewChild('canvasElement') canvasElement?: ElementRef<HTMLCanvasElement>;

  poseLandmarker: PoseLandmarker | null = null;
  webcamRunning = signal(false);
  measurements = signal<BodyMeasurements | null>(null);
  statusText = signal<string>('Initializing AI body tracking...');
  statusColor = signal<string>('text-yellow-400');

  private animationFrameId: number | null = null;
  private lastVideoTime = -1;
  private lastDetectTimestamp = 0;
  private lastMeasurementSendMs = 0;
  private lastSellerPoseSendMs = 0;
  private lastClothUploadMs = 0;
  private lastClothDrawMs = 0;
  private lastLumaUpdateMs = 0;
  private smoothedPixelsPerCm = 0;
  private smoothedLumaGain = 1.0;

  private lastPoseLandmarks: NormalizedLandmark[] | null = null;
  private smoothedLocalQuad: PoseQuad | null = null;
  private latestSellerPose: PoseQuad | null = null;

  // Offscreen canonical cloth & independent sleeve canvases
  private sellerClothCanvas: HTMLCanvasElement | null = null;
  private sellerClothCtx: CanvasRenderingContext2D | null = null;
  private sellerSleeveLCanvas: HTMLCanvasElement | null = null;
  private sellerSleeveLCtx: CanvasRenderingContext2D | null = null;
  private sellerSleeveRCanvas: HTMLCanvasElement | null = null;
  private sellerSleeveRCtx: CanvasRenderingContext2D | null = null;
  private sellerPreviewCanvas: HTMLCanvasElement | null = null;
  private sellerPreviewCtx: CanvasRenderingContext2D | null = null;

  private buyerClothCanvas: HTMLCanvasElement | null = null;
  private buyerClothCtx: CanvasRenderingContext2D | null = null;
  private buyerSleeveLCanvas: HTMLCanvasElement | null = null;
  private buyerSleeveLCtx: CanvasRenderingContext2D | null = null;
  private buyerSleeveRCanvas: HTMLCanvasElement | null = null;
  private buyerSleeveRCtx: CanvasRenderingContext2D | null = null;
  private buyerCompositeCanvas: HTMLCanvasElement | null = null;
  private buyerCompositeCtx: CanvasRenderingContext2D | null = null;

  // Reusable MediaPipe segmentation alpha mask canvas (used to clip wall/background bleed)
  private segMaskCanvas: HTMLCanvasElement | null = null;
  private segMaskCtx: CanvasRenderingContext2D | null = null;
  private segMaskSoftCanvas: HTMLCanvasElement | null = null;
  private segMaskSoftCtx: CanvasRenderingContext2D | null = null;
  private segMaskImageData: ImageData | null = null;
  private hasSegMask = false;

  // Tiny canvas for fast ambient lighting luminance sampling
  private lumaSampleCanvas: HTMLCanvasElement | null = null;
  private lumaSampleCtx: CanvasRenderingContext2D | null = null;

  private fallbackClothImage: HTMLImageElement | null = null;
  private hasExtractedBuyerCloth = false;
  private hasExtractedBuyerSleeves = false;

  ngOnInit() {
    if (isPlatformBrowser(this.platformId)) {
      const makeCanvas = (w: number, h: number) => {
        const c = document.createElement('canvas');
        c.width = w;
        c.height = h;
        return { c, ctx: c.getContext('2d') };
      };

      const sCloth = makeCanvas(CLOTH_W, CLOTH_H);
      this.sellerClothCanvas = sCloth.c;
      this.sellerClothCtx = sCloth.ctx;

      const sSleeveL = makeCanvas(SLEEVE_W, SLEEVE_H);
      this.sellerSleeveLCanvas = sSleeveL.c;
      this.sellerSleeveLCtx = sSleeveL.ctx;

      const sSleeveR = makeCanvas(SLEEVE_W, SLEEVE_H);
      this.sellerSleeveRCanvas = sSleeveR.c;
      this.sellerSleeveRCtx = sSleeveR.ctx;

      const sPreview = makeCanvas(CLOTH_W, CLOTH_H);
      this.sellerPreviewCanvas = sPreview.c;
      this.sellerPreviewCtx = sPreview.ctx;

      const bCloth = makeCanvas(CLOTH_W, CLOTH_H);
      this.buyerClothCanvas = bCloth.c;
      this.buyerClothCtx = bCloth.ctx;

      const bSleeveL = makeCanvas(SLEEVE_W, SLEEVE_H);
      this.buyerSleeveLCanvas = bSleeveL.c;
      this.buyerSleeveLCtx = bSleeveL.ctx;

      const bSleeveR = makeCanvas(SLEEVE_W, SLEEVE_H);
      this.buyerSleeveRCanvas = bSleeveR.c;
      this.buyerSleeveRCtx = bSleeveR.ctx;

      const bComp = makeCanvas(640, 480);
      this.buyerCompositeCanvas = bComp.c;
      this.buyerCompositeCtx = bComp.ctx;

      const seg = makeCanvas(SEG_MASK_W, SEG_MASK_H);
      this.segMaskCanvas = seg.c;
      this.segMaskCtx = seg.ctx;
      this.segMaskImageData = seg.ctx ? seg.ctx.createImageData(SEG_MASK_W, SEG_MASK_H) : null;

      const segSoft = makeCanvas(SEG_MASK_W, SEG_MASK_H);
      this.segMaskSoftCanvas = segSoft.c;
      this.segMaskSoftCtx = segSoft.ctx;

      const luma = makeCanvas(24, 24);
      this.lumaSampleCanvas = luma.c;
      this.lumaSampleCtx = luma.ctx;
    }
  }

  async ngAfterViewInit() {
    if (isPlatformBrowser(this.platformId)) {
      await this.initializeMediaPipe();
    }
  }

  ngOnDestroy() {
    this.leaveCall();
  }

  async initializeMediaPipe() {
    try {
      const vision = await FilesetResolver.forVisionTasks(
        'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.12/wasm',
      );
      try {
        this.poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath:
              'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
            delegate: 'GPU',
          },
          runningMode: 'VIDEO',
          numPoses: 1,
          outputSegmentationMasks: true,
        });
      } catch {
        this.poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath:
              'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
            delegate: 'CPU',
          },
          runningMode: 'VIDEO',
          numPoses: 1,
          outputSegmentationMasks: true,
        });
      }
      this.statusText.set('Ready. Select a role to join the call.');
      this.statusColor.set('text-emerald-400');
    } catch (error) {
      console.error(error);
      this.statusText.set('Error loading AI tracking model.');
      this.statusColor.set('text-red-500');
    }
  }

  private connectTryOnStream() {
    this.disconnectTryOnStream();
    if (!isPlatformBrowser(this.platformId)) return;

    const url = `/api/tryon/events?room=${encodeURIComponent(CHANNEL_NAME)}`;
    const es = new EventSource(url);
    this.tryOnEventSource = es;

    es.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data) as {
          type?: string;
          sellerPose?: PoseQuad | null;
          pose?: PoseQuad | null;
          clothDataUrl?: string | null;
          dataUrl?: string | null;
          measurements?: BodyMeasurements | null;
          enabled?: boolean;
          cleared?: boolean;
        };

        this.ngZone.run(() => {
          if (data.type === 'state') {
            if (typeof data.enabled === 'boolean') {
              this.transferEnabled.set(data.enabled);
            }
            if (data.sellerPose) {
              this.latestSellerPose = data.sellerPose;
              this.sellerPoseDetected.set(true);
            }
            if (data.clothDataUrl) {
              this.loadFallbackClothImage(data.clothDataUrl);
            }
            if (this.role() === 'seller' && data.measurements) {
              this.measurements.set(data.measurements);
            }
          } else if (data.type === 'seller-pose' && data.pose) {
            this.latestSellerPose = data.pose;
            this.sellerPoseDetected.set(true);
          } else if (data.type === 'cloth' && data.dataUrl) {
            this.loadFallbackClothImage(data.dataUrl);
          } else if (data.type === 'transfer') {
            if (typeof data.enabled === 'boolean') {
              this.transferEnabled.set(data.enabled);
            }
            if (data.cleared) {
              this.latestSellerPose = null;
              this.fallbackClothImage = null;
              this.hasExtractedBuyerCloth = false;
              this.hasExtractedBuyerSleeves = false;
              this.sellerPoseDetected.set(false);
              this.clothLiveStatus.set('Waiting for seller body...');
              this.capturedClothPreviewUrl.set(null);
            }
          } else if (data.type === 'measurements' && this.role() === 'seller' && data.measurements) {
            this.measurements.set(data.measurements);
          }
        });
      } catch {
        // Ignore malformed SSE payloads.
      }
    };
  }

  private loadFallbackClothImage(dataUrl: string) {
    if (!isPlatformBrowser(this.platformId)) return;
    const img = new Image();
    img.onload = () => {
      this.fallbackClothImage = img;
      if (this.role() === 'buyer') {
        this.clothLiveStatus.set("Wrapping seller's live clothes");
      }
    };
    img.src = dataUrl;
  }

  private disconnectTryOnStream() {
    if (this.tryOnEventSource) {
      this.tryOnEventSource.close();
      this.tryOnEventSource = null;
    }
  }

  private sendSellerPoseToRoom(pose: PoseQuad) {
    const now = performance.now();
    if (now - this.lastSellerPoseSendMs < 85) return; // ~12 FPS pose landmarks
    this.lastSellerPoseSendMs = now;

    fetch('/api/tryon/seller-pose', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ room: CHANNEL_NAME, pose }),
    }).catch(() => {
      // Best-effort live pose stream.
    });
  }

  private uploadClothSnapshot(canvas: HTMLCanvasElement) {
    const now = performance.now();
    if (now - this.lastClothUploadMs < 200) return; // ~5 FPS high-quality segmented cutout
    this.lastClothUploadMs = now;

    let dataUrl = canvas.toDataURL('image/webp', 0.78);
    if (!dataUrl.startsWith('data:image/webp')) {
      dataUrl = canvas.toDataURL('image/png');
    }
    this.capturedClothPreviewUrl.set(dataUrl);

    if (!this.transferEnabled() || dataUrl.length > 375_000) return;

    fetch('/api/tryon/cloth', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ room: CHANNEL_NAME, dataUrl }),
    }).catch(() => {
      // Best-effort cloth backup stream.
    });
  }

  private sendMeasurementsToRoom(measurements: BodyMeasurements) {
    const now = performance.now();
    if (now - this.lastMeasurementSendMs < 600) return;
    this.lastMeasurementSendMs = now;

    fetch('/api/tryon/measurements', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ room: CHANNEL_NAME, measurements }),
    }).catch(() => {
      // Best-effort measurement sync.
    });
  }

  toggleTransferEnabled() {
    const next = !this.transferEnabled();
    this.transferEnabled.set(next);
    if (!isPlatformBrowser(this.platformId)) return;

    fetch('/api/tryon/transfer', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ room: CHANNEL_NAME, enabled: next }),
    }).catch(() => {
      // Ignore transient network errors.
    });
  }

  toggleTrackingLines() {
    this.showTrackingLines.update((v) => !v);
  }

  onFitScaleChange(event: Event) {
    const input = event.target as HTMLInputElement | null;
    if (!input) return;
    const parsed = Number.parseFloat(input.value);
    if (Number.isFinite(parsed)) {
      this.fitScale.set(Math.max(0.9, Math.min(1.2, Math.round(parsed * 100) / 100)));
    }
  }

  async joinCall(selectedRole: 'seller' | 'buyer') {
    if (!isPlatformBrowser(this.platformId)) return;

    if (!this.poseLandmarker) {
      this.statusText.set('Please wait for the AI model to load.');
      this.statusColor.set('text-yellow-400');
      return;
    }

    const attemptId = ++this.joinAttemptId;
    const isStale = () => attemptId !== this.joinAttemptId;

    this.role.set(selectedRole);
    this.inCall.set(true);
    this.smoothedLocalQuad = null;
    this.lastPoseLandmarks = null;
    this.latestSellerPose = null;
    this.hasExtractedBuyerCloth = false;
    this.hasExtractedBuyerSleeves = false;
    this.hasSegMask = false;
    this.smoothedLumaGain = 1.0;
    this.fallbackClothImage = null;
    this.capturedClothPreviewUrl.set(null);
    this.sellerPoseDetected.set(false);
    this.buyerPoseDetected.set(false);
    this.transferEnabled.set(true);
    this.clothLiveStatus.set(
      selectedRole === 'seller'
        ? 'Stand in frame to capture your clothes'
        : 'Waiting for seller body...',
    );
    this.statusText.set('Connecting to call...');
    this.statusColor.set('text-yellow-400');

    this.connectTryOnStream();

    try {
      const AgoraRTC = (await import('agora-rtc-sdk-ng')).default;
      if (isStale()) return;

      const client = AgoraRTC.createClient({ mode: 'rtc', codec: 'vp8' });
      this.agoraClient = client;

      client.on('user-published', async (user, mediaType) => {
        if (this.agoraClient !== client) return;
        await client.subscribe(user, mediaType);
        if (mediaType === 'video') {
          const track = user.videoTrack || null;
          this.remoteVideoTrack = track;
          this.hasRemoteVideo.set(!!track);
          setTimeout(() => {
            if (this.remoteVideoContainer && track) {
              this.remoteVideoContainer.nativeElement.innerHTML = '';
              track.play(this.remoteVideoContainer.nativeElement);
            }
            // Attach remote video track to a hidden <video> so the Buyer can sample
            // crisp full-resolution cloth pixels directly from the Seller's live camera.
            if (this.role() === 'buyer' && this.remoteHiddenVideo && track) {
              const hiddenVid = this.remoteHiddenVideo.nativeElement;
              hiddenVid.srcObject = new MediaStream([track.getMediaStreamTrack()]);
              hiddenVid.play().catch(() => {
                // Play may wait until frames arrive.
              });
            }
          }, 50);
        }
        if (mediaType === 'audio') {
          this.remoteAudioTrack = user.audioTrack || null;
          this.remoteAudioTrack?.play();
        }
      });

      client.on('user-unpublished', (_user, mediaType) => {
        if (mediaType === 'video') {
          if (this.remoteVideoContainer) {
            this.remoteVideoContainer.nativeElement.innerHTML = '';
          }
          if (this.remoteHiddenVideo) {
            this.remoteHiddenVideo.nativeElement.srcObject = null;
          }
          this.remoteVideoTrack = null;
          this.hasRemoteVideo.set(false);
          this.hasExtractedBuyerCloth = false;
        }
      });

      const attachTokenRenewal = () => {
        client.on('token-privilege-will-expire', async () => {
          if (this.agoraClient !== client) return;
          try {
            const renewRes = await fetch('/api/agora-token', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ channelName: CHANNEL_NAME }),
            });
            const renewPayload = (await renewRes.json().catch(() => null)) as {
              token?: string;
            } | null;
            if (renewRes.ok && renewPayload?.token && this.agoraClient === client) {
              await client.renewToken(renewPayload.token);
            }
          } catch (renewErr) {
            console.error('Failed to renew Agora token:', renewErr);
          }
        });
      };

      let activeAppId = AGORA_APP_ID;
      let hasCertificate = false;

      try {
        const cfgRes = await fetch('/api/agora-config', { cache: 'no-store' });
        const cfg = (await cfgRes.json().catch(() => null)) as {
          appId?: string;
          hasCertificate?: boolean;
        } | null;
        if (cfgRes.ok && cfg?.appId) {
          activeAppId = cfg.appId;
          hasCertificate = Boolean(cfg.hasCertificate);
        }
      } catch {
        // Fall back to default client App ID.
      }
      if (isStale()) return;

      const joinWithServerToken = async () => {
        const tokenRes = await fetch('/api/agora-token', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ channelName: CHANNEL_NAME }),
        });
        const tokenPayload = (await tokenRes.json().catch(() => null)) as {
          appId?: string;
          token?: string;
          uid?: number;
          error?: string;
        } | null;

        if (!tokenRes.ok || !tokenPayload?.token) {
          throw new Error(tokenPayload?.error || 'Could not obtain call token from server.');
        }
        if (isStale()) return;

        const targetAppId = tokenPayload.appId || activeAppId;
        attachTokenRenewal();
        await client.join(targetAppId, CHANNEL_NAME, tokenPayload.token, tokenPayload.uid ?? null);
        this.tokenRequiredAppIds.add(targetAppId);
      };

      if (this.tokenRequiredAppIds.has(activeAppId) && hasCertificate) {
        await joinWithServerToken();
      } else {
        try {
          await client.join(activeAppId, CHANNEL_NAME, null, null);
        } catch (joinErr) {
          if (isStale()) return;
          const joinMsg = joinErr instanceof Error ? joinErr.message : String(joinErr);
          if (joinMsg.includes('dynamic use static key')) {
            await joinWithServerToken();
          } else {
            throw joinErr;
          }
        }
      }
      if (isStale()) return;

      let micTrack: IMicrophoneAudioTrack | null = null;
      try {
        micTrack = await AgoraRTC.createMicrophoneAudioTrack();
      } catch (micErr) {
        console.warn('Microphone unavailable or permission denied; continuing with video only:', micErr);
        micTrack = null;
      }
      if (isStale()) {
        micTrack?.close();
        return;
      }
      this.localAudioTrack = micTrack;

      const camTrack = await AgoraRTC.createCameraVideoTrack({
        encoderConfig: { width: 640, height: 480, frameRate: 30 },
      });
      if (isStale()) {
        camTrack.close();
        return;
      }
      this.rawCameraTrack = camTrack;

      const video = this.videoElement?.nativeElement;
      const canvas = this.canvasElement?.nativeElement;
      if (video) {
        video.srcObject = new MediaStream([camTrack.getMediaStreamTrack()]);
        try {
          await video.play();
        } catch {
          // Will render as soon as frames arrive.
        }
      }
      if (isStale()) return;

      this.webcamRunning.set(true);
      this.renderFrameOnce();
      this.predictWebcam();

      // Seller publishes CLEAN raw camera so Buyer extracts pure cloth pixels (no skeleton baked in).
      // Buyer publishes the AR try-on canvas stream so Seller sees their own clothes wrapped on the Buyer.
      let publishVideoTrack: ILocalVideoTrack = camTrack;
      if (selectedRole === 'buyer' && canvas && typeof canvas.captureStream === 'function') {
        try {
          const stream = canvas.captureStream(30);
          const canvasVideoTrack = stream.getVideoTracks()[0];
          if (canvasVideoTrack) {
            this.canvasStream = stream;
            publishVideoTrack = AgoraRTC.createCustomVideoTrack({
              mediaStreamTrack: canvasVideoTrack,
              optimizationMode: 'motion',
            });
          }
        } catch (err) {
          console.warn('Falling back to raw camera stream for buyer:', err);
        }
      }
      if (isStale()) {
        if (publishVideoTrack !== camTrack) {
          publishVideoTrack.close();
        }
        return;
      }
      this.localVideoTrack = publishVideoTrack;

      const tracksToPublish = micTrack ? [micTrack, publishVideoTrack] : [publishVideoTrack];
      await client.publish(tracksToPublish);
      if (isStale()) return;

      this.statusText.set(
        micTrack
          ? selectedRole === 'seller'
            ? 'Live: capturing clothes from your body'
            : 'Live: ready to wrap seller clothes'
          : 'Connected (video only — mic permission denied).',
      );
      this.statusColor.set('text-emerald-400');
    } catch (error) {
      if (isStale()) return;
      console.error('Error joining call:', error);
      const errMsg = error instanceof Error ? error.message : String(error);
      await this.leaveCall();
      if (errMsg.includes('AGORA_APP_CERTIFICATE')) {
        this.statusText.set('Set AGORA_APP_CERTIFICATE in Settings → Secrets to join calls.');
      } else if (
        errMsg.includes('dynamic use static key') ||
        errMsg.includes('CAN_NOT_GET_GATEWAY_SERVER')
      ) {
        this.statusText.set('Agora token rejected. Check AGORA_APP_CERTIFICATE and AGORA_APP_ID.');
      } else if (errMsg.includes('NotAllowedError') || errMsg.includes('PERMISSION_DENIED')) {
        this.statusText.set('Camera permission denied. Allow camera access and try again.');
      } else {
        this.statusText.set('Failed to join call.');
      }
      this.statusColor.set('text-red-500');
    }
  }

  async leaveCall() {
    const wasSeller = this.role() === 'seller';
    this.joinAttemptId++;
    this.disconnectTryOnStream();

    if (wasSeller && isPlatformBrowser(this.platformId)) {
      fetch('/api/tryon/transfer', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ room: CHANNEL_NAME, clear: true, enabled: true }),
      }).catch(() => {
        // Best-effort clear.
      });
    }

    this.webcamRunning.set(false);
    this.inCall.set(false);
    this.role.set(null);
    this.measurements.set(null);
    this.remoteVideoTrack = null;
    this.remoteAudioTrack = null;
    this.hasRemoteVideo.set(false);
    this.smoothedLocalQuad = null;
    this.lastPoseLandmarks = null;
    this.latestSellerPose = null;
    this.fallbackClothImage = null;
    this.hasExtractedBuyerCloth = false;
    this.hasExtractedBuyerSleeves = false;
    this.hasSegMask = false;
    this.smoothedLumaGain = 1.0;
    this.capturedClothPreviewUrl.set(null);
    this.sellerPoseDetected.set(false);
    this.buyerPoseDetected.set(false);
    this.lastVideoTime = -1;

    if (isPlatformBrowser(this.platformId) && this.animationFrameId) {
      cancelAnimationFrame(this.animationFrameId);
      this.animationFrameId = null;
    }

    if (this.remoteHiddenVideo) {
      this.remoteHiddenVideo.nativeElement.srcObject = null;
    }

    if (this.canvasStream) {
      this.canvasStream.getTracks().forEach((t) => t.stop());
      this.canvasStream = null;
    }

    this.localAudioTrack?.close();
    this.localAudioTrack = null;

    if (this.localVideoTrack && this.localVideoTrack !== this.rawCameraTrack) {
      this.localVideoTrack.close();
    }
    this.localVideoTrack = null;

    this.rawCameraTrack?.close();
    this.rawCameraTrack = null;

    const client = this.agoraClient;
    this.agoraClient = null;
    if (client) {
      try {
        await client.leave();
      } catch {
        // Ignore leave errors on teardown.
      }
    }

    this.statusText.set('Ready. Select a role to join the call.');
    this.statusColor.set('text-emerald-400');
  }

  private renderFrameOnce() {
    const video = this.videoElement?.nativeElement;
    const canvas = this.canvasElement?.nativeElement;
    if (!video || !canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = video.videoWidth || 640;
    const h = video.videoHeight || 480;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    if (video.readyState >= 2) {
      ctx.drawImage(video, 0, 0, w, h);
    } else {
      ctx.fillStyle = '#0a0a0a';
      ctx.fillRect(0, 0, w, h);
    }
  }

  private predictWebcam = () => {
    if (!this.webcamRunning()) return;

    const video = this.videoElement?.nativeElement;
    const canvas = this.canvasElement?.nativeElement;
    const canvasCtx = canvas?.getContext('2d');

    if (video && canvas && canvasCtx && video.readyState >= 2) {
      const w = video.videoWidth || 640;
      const h = video.videoHeight || 480;
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }

      // Detect pose & segmentation mask on local video frame (runs for BOTH seller and buyer!)
      if (this.poseLandmarker && this.lastVideoTime !== video.currentTime) {
        this.lastVideoTime = video.currentTime;
        const nowTs = Math.max(this.lastDetectTimestamp + 1, Math.round(performance.now()));
        this.lastDetectTimestamp = nowTs;
        try {
          const poseResult = this.poseLandmarker.detectForVideo(video, nowTs);
          if (poseResult.landmarks && poseResult.landmarks.length > 0) {
            this.lastPoseLandmarks = poseResult.landmarks[0];
            this.processLocalPose(this.lastPoseLandmarks, w, h);
          }
          const segMask = poseResult.segmentationMasks?.[0];
          if (segMask) {
            try {
              this.updateSegmentationMask(segMask);
            } finally {
              segMask.close();
            }
          }
        } catch {
          // Retain previous landmarks & mask if a single frame fails.
        }
      }

      // Draw live camera frame
      canvasCtx.save();
      canvasCtx.drawImage(video, 0, 0, w, h);

      if (this.role() === 'seller') {
        // Extract real garment pixels (torso + independent sleeves) from the CLEAN video element
        if (this.smoothedLocalQuad && this.sellerClothCanvas && this.sellerClothCtx) {
          const now = performance.now();
          if (now - this.lastClothDrawMs >= 50) {
            this.lastClothDrawMs = now;
            const ep = this.computeGarmentEndpoints(this.smoothedLocalQuad, w, h);
            if (ep) {
              const torsoOk = this.extractTorsoToCanvas(
                video,
                w,
                h,
                ep,
                this.sellerClothCtx,
                this.hasSegMask,
              );
              if (torsoOk) {
                if (this.sellerSleeveLCtx) {
                  this.extractSleeveToCanvas(
                    video,
                    w,
                    h,
                    ep,
                    'left',
                    this.sellerSleeveLCtx,
                    this.hasSegMask,
                  );
                }
                if (this.sellerSleeveRCtx) {
                  this.extractSleeveToCanvas(
                    video,
                    w,
                    h,
                    ep,
                    'right',
                    this.sellerSleeveRCtx,
                    this.hasSegMask,
                  );
                }
                if (this.sellerPreviewCanvas && this.sellerPreviewCtx) {
                  this.composeSellerPreview(ep, this.sellerPreviewCtx);
                  this.uploadClothSnapshot(this.sellerPreviewCanvas);
                } else {
                  this.uploadClothSnapshot(this.sellerClothCanvas);
                }
              }
            }
          }

          // Highlight the real cloth endpoint seams on the Seller's preview canvas.
          if (this.showTrackingLines()) {
            this.drawGarmentOutline(canvasCtx, this.smoothedLocalQuad, w, h, true);
          }
        }
      } else if (this.role() === 'buyer') {
        // Primary path: sample Seller's live Agora video stream (zero-lag 30 FPS) using exact cloth endpoints.
        if (this.transferEnabled() && this.latestSellerPose && this.buyerClothCtx) {
          const remoteVid = this.remoteHiddenVideo?.nativeElement;
          if (remoteVid && remoteVid.readyState >= 2 && remoteVid.videoWidth > 0) {
            const rvW = remoteVid.videoWidth;
            const rvH = remoteVid.videoHeight;
            const sellerEp = this.computeGarmentEndpoints(this.latestSellerPose, rvW, rvH);
            if (sellerEp) {
              const ok = this.extractTorsoToCanvas(
                remoteVid,
                rvW,
                rvH,
                sellerEp,
                this.buyerClothCtx,
                false,
              );
              if (ok) {
                this.hasExtractedBuyerCloth = true;
                let sleevesOk = false;
                if (this.buyerSleeveLCtx && this.buyerSleeveRCtx) {
                  const sL = this.extractSleeveToCanvas(
                    remoteVid,
                    rvW,
                    rvH,
                    sellerEp,
                    'left',
                    this.buyerSleeveLCtx,
                    false,
                  );
                  const sR = this.extractSleeveToCanvas(
                    remoteVid,
                    rvW,
                    rvH,
                    sellerEp,
                    'right',
                    this.buyerSleeveRCtx,
                    false,
                  );
                  sleevesOk = sL && sR;
                }
                this.hasExtractedBuyerSleeves = sleevesOk;
                if (this.clothLiveStatus() !== "Wrapping seller's live clothes") {
                  this.clothLiveStatus.set("Wrapping seller's live clothes");
                }
              }
            }
          }
        }

        // Wrap the Seller's extracted real garment onto the Buyer's live body (torso + independent sleeves).
        if (this.transferEnabled() && this.smoothedLocalQuad) {
          const buyerEp = this.computeGarmentEndpoints(this.smoothedLocalQuad, w, h);
          if (buyerEp) {
            const useLiveSplit =
              this.hasExtractedBuyerCloth &&
              this.hasExtractedBuyerSleeves &&
              this.buyerClothCanvas &&
              this.buyerSleeveLCanvas &&
              this.buyerSleeveRCanvas;

            if (useLiveSplit) {
              this.updateAmbientLumaGain(this.buyerClothCanvas!, video, w, h, buyerEp);
              this.drawWarpedGarmentOnBuyer(
                canvasCtx,
                this.buyerClothCanvas!,
                this.buyerSleeveLCanvas,
                this.buyerSleeveRCanvas,
                buyerEp,
                w,
                h,
              );
            } else if (this.fallbackClothImage) {
              this.updateAmbientLumaGain(this.fallbackClothImage, video, w, h, buyerEp);
              this.drawWarpedGarmentOnBuyer(
                canvasCtx,
                this.fallbackClothImage,
                null,
                null,
                buyerEp,
                w,
                h,
              );
            }
          }
        }

        if (this.showTrackingLines() && this.smoothedLocalQuad) {
          this.drawGarmentOutline(canvasCtx, this.smoothedLocalQuad, w, h, false);
        }
      }

      // Draw subtle underlying skeleton connectors when enabled.
      if (this.showTrackingLines() && this.lastPoseLandmarks) {
        this.drawSkeleton(canvasCtx, this.lastPoseLandmarks);
      }

      canvasCtx.restore();
    }

    if (this.webcamRunning()) {
      this.animationFrameId = requestAnimationFrame(this.predictWebcam);
    }
  };

  private updateSegmentationMask(mask: {
    width: number;
    height: number;
    getAsFloat32Array(): Float32Array;
  }) {
    if (!this.segMaskCtx || !this.segMaskImageData || !this.segMaskCanvas) return;
    const srcW = mask.width;
    const srcH = mask.height;
    if (srcW <= 0 || srcH <= 0) return;

    const floats = mask.getAsFloat32Array();
    const out = this.segMaskImageData.data;

    for (let y = 0; y < SEG_MASK_H; y++) {
      const sy = Math.min(srcH - 1, Math.floor((y / SEG_MASK_H) * srcH));
      const rowOffset = sy * srcW;
      for (let x = 0; x < SEG_MASK_W; x++) {
        const sx = Math.min(srcW - 1, Math.floor((x / SEG_MASK_W) * srcW));
        const conf = floats[rowOffset + sx] ?? 0;
        // Smoothstep-style confidence ramp eliminates jagged halo & keeps cloth edges crisp.
        const norm = Math.max(0, Math.min(1, (conf - 0.30) / 0.38));
        const alpha = Math.round(norm * norm * (3 - 2 * norm) * 255);
        const i = (y * SEG_MASK_W + x) * 4;
        out[i] = 255;
        out[i + 1] = 255;
        out[i + 2] = 255;
        out[i + 3] = alpha;
      }
    }

    this.segMaskCtx.putImageData(this.segMaskImageData, 0, 0);

    if (this.segMaskSoftCtx) {
      this.segMaskSoftCtx.save();
      this.segMaskSoftCtx.clearRect(0, 0, SEG_MASK_W, SEG_MASK_H);
      try {
        this.segMaskSoftCtx.filter = 'blur(2px)';
      } catch {
        // Fallback without blur if browser filter is unavailable.
      }
      this.segMaskSoftCtx.drawImage(this.segMaskCanvas, 0, 0);
      this.segMaskSoftCtx.restore();
    }

    this.hasSegMask = true;
  }

  private computePoseQuad(landmarks: NormalizedLandmark[]): PoseQuad | null {
    const lS = landmarks[11];
    const rS = landmarks[12];
    if (!lS || !rS) return null;

    // Order left-to-right in normalized image space so atan2 never flips 180° upside down.
    const leftIsL = lS.x <= rS.x;
    const sL: Point2D = {
      x: leftIsL ? lS.x : rS.x,
      y: leftIsL ? lS.y : rS.y,
      visibility: leftIsL ? lS.visibility : rS.visibility,
    };
    const sR: Point2D = {
      x: leftIsL ? rS.x : lS.x,
      y: leftIsL ? rS.y : lS.y,
      visibility: leftIsL ? rS.visibility : lS.visibility,
    };

    const dx = sR.x - sL.x;
    const dy = sR.y - sL.y;
    const shoulderW = Math.hypot(dx, dy);
    if (shoulderW < 0.05) return null;

    const lE = landmarks[leftIsL ? 13 : 14];
    const rE = landmarks[leftIsL ? 14 : 13];
    const lW = landmarks[leftIsL ? 15 : 16];
    const rW = landmarks[leftIsL ? 16 : 15];
    const lH = landmarks[leftIsL ? 23 : 24];
    const rH = landmarks[leftIsL ? 24 : 23];
    const mL = landmarks[leftIsL ? 9 : 10];
    const mR = landmarks[leftIsL ? 10 : 9];
    const nose = landmarks[0];

    const hipsVisible =
      (lH?.visibility ?? 0) > 0.4 &&
      (rH?.visibility ?? 0) > 0.4 &&
      (lH.y + rH.y) / 2 > (sL.y + sR.y) / 2 + shoulderW * 0.55 &&
      (lH.y + rH.y) / 2 < 1.15;

    let hL: Point2D;
    let hR: Point2D;

    if (hipsVisible) {
      hL = { x: lH.x, y: lH.y, visibility: lH.visibility };
      hR = { x: rH.x, y: rH.y, visibility: rH.visibility };
    } else {
      // Estimate hips smoothly below shoulders when seated / chest-up in front of a webcam.
      const perpX = -dy / shoulderW;
      const perpY = dx / shoulderW;
      const torsoLen = shoulderW * 1.4;
      const insetX = dx * 0.06;
      const insetY = dy * 0.06;
      hL = { x: sL.x + insetX + perpX * torsoLen, y: sL.y + insetY + perpY * torsoLen, visibility: 0.5 };
      hR = { x: sR.x - insetX + perpX * torsoLen, y: sR.y - insetY + perpY * torsoLen, visibility: 0.5 };
    }

    const quad: PoseQuad = { sL, sR, hL, hR, hipsVisible };
    if (lE && (lE.visibility ?? 0) > 0.35) {
      quad.eL = { x: lE.x, y: lE.y, visibility: lE.visibility };
    }
    if (rE && (rE.visibility ?? 0) > 0.35) {
      quad.eR = { x: rE.x, y: rE.y, visibility: rE.visibility };
    }
    if (lW && (lW.visibility ?? 0) > 0.3) {
      quad.wL = { x: lW.x, y: lW.y, visibility: lW.visibility };
    }
    if (rW && (rW.visibility ?? 0) > 0.3) {
      quad.wR = { x: rW.x, y: rW.y, visibility: rW.visibility };
    }
    if (mL && (mL.visibility ?? 0) > 0.3) {
      quad.mouthL = { x: mL.x, y: mL.y, visibility: mL.visibility };
    }
    if (mR && (mR.visibility ?? 0) > 0.3) {
      quad.mouthR = { x: mR.x, y: mR.y, visibility: mR.visibility };
    }
    if (nose) {
      quad.nose = { x: nose.x, y: nose.y, visibility: nose.visibility };
    }
    return quad;
  }

  private smoothPoint(prev: Point2D | undefined, next: Point2D | undefined, alpha: number): Point2D | undefined {
    if (!next) return prev;
    if (!prev) return { ...next };
    return {
      x: prev.x + (next.x - prev.x) * alpha,
      y: prev.y + (next.y - prev.y) * alpha,
      visibility: next.visibility,
    };
  }

  private processLocalPose(landmarks: NormalizedLandmark[], w: number, h: number) {
    const quad = this.computePoseQuad(landmarks);
    if (!quad) return;

    if (!this.smoothedLocalQuad) {
      this.smoothedLocalQuad = quad;
    } else {
      const a = 0.36;
      this.smoothedLocalQuad = {
        sL: this.smoothPoint(this.smoothedLocalQuad.sL, quad.sL, a)!,
        sR: this.smoothPoint(this.smoothedLocalQuad.sR, quad.sR, a)!,
        hL: this.smoothPoint(this.smoothedLocalQuad.hL, quad.hL, a)!,
        hR: this.smoothPoint(this.smoothedLocalQuad.hR, quad.hR, a)!,
        eL: this.smoothPoint(this.smoothedLocalQuad.eL, quad.eL, a),
        eR: this.smoothPoint(this.smoothedLocalQuad.eR, quad.eR, a),
        wL: this.smoothPoint(this.smoothedLocalQuad.wL, quad.wL, a),
        wR: this.smoothPoint(this.smoothedLocalQuad.wR, quad.wR, a),
        mouthL: this.smoothPoint(this.smoothedLocalQuad.mouthL, quad.mouthL, a),
        mouthR: this.smoothPoint(this.smoothedLocalQuad.mouthR, quad.mouthR, a),
        nose: this.smoothPoint(this.smoothedLocalQuad.nose, quad.nose, a),
        hipsVisible: quad.hipsVisible,
      };
    }

    if (this.role() === 'seller') {
      if (!this.sellerPoseDetected()) {
        this.ngZone.run(() => {
          this.sellerPoseDetected.set(true);
          this.clothLiveStatus.set('Capturing your clothes live');
        });
      }
      this.sendSellerPoseToRoom(this.smoothedLocalQuad);
    } else if (this.role() === 'buyer') {
      if (!this.buyerPoseDetected()) {
        this.ngZone.run(() => this.buyerPoseDetected.set(true));
      }
      this.updateBuyerMeasurements(landmarks, w, h);
    }
  }

  /**
   * Computes actual outer cloth endpoints (collar below mouth/chin, shoulder seams,
   * sleeve cuff corners aligned with elbow/wrist vectors, armpits, waist, and curved hem).
   */
  private computeGarmentEndpoints(pose: PoseQuad, w: number, h: number): GarmentEndpoints | null {
    const sL = { x: pose.sL.x * w, y: pose.sL.y * h };
    const sR = { x: pose.sR.x * w, y: pose.sR.y * h };
    const hL = { x: pose.hL.x * w, y: pose.hL.y * h };
    const hR = { x: pose.hR.x * w, y: pose.hR.y * h };

    const dx = sR.x - sL.x;
    const dy = sR.y - sL.y;
    const shoulderW = Math.hypot(dx, dy);
    if (shoulderW < 24) return null;

    const ux = dx / shoulderW;
    const uy = dy / shoulderW;
    // Perpendicular vector pointing down along the torso
    const px = -uy;
    const py = ux;

    const midS = { x: (sL.x + sR.x) / 2, y: (sL.y + sR.y) / 2 };
    const midH = { x: (hL.x + hR.x) / 2, y: (hL.y + hR.y) / 2 };
    const torsoH = Math.max(Math.hypot(midH.x - midS.x, midH.y - midS.y), shoulderW * 1.12);
    const shoulderAngle = Math.atan2(dy, dx);

    // Subtle yaw offset (turns garment center slightly as head/nose turns)
    let yawOffset = 0;
    if (pose.nose) {
      const nPx = pose.nose.x * w - midS.x;
      const nPy = pose.nose.y * h - midS.y;
      const projX = nPx * ux + nPy * uy;
      yawOffset = Math.max(-0.18, Math.min(0.18, projX / shoulderW));
    }

    // Collar center anchored cleanly below mouth/chin to exclude face & neck skin
    let collarDepth = shoulderW * 0.14;
    if (pose.mouthL && pose.mouthR) {
      const mMidX = ((pose.mouthL.x + pose.mouthR.x) / 2) * w;
      const mMidY = ((pose.mouthL.y + pose.mouthR.y) / 2) * h;
      const mouthToShoulder = (midS.x - mMidX) * px + (midS.y - mMidY) * py;
      // Place neckline well below mouth/chin
      collarDepth = Math.max(
        shoulderW * 0.05,
        Math.min(shoulderW * 0.24, shoulderW * 0.16 - mouthToShoulder * 0.12),
      );
    }

    const collarCenter: Point2D = {
      x: midS.x + px * collarDepth,
      y: midS.y + py * collarDepth,
    };

    const neckSpread = shoulderW * 0.22;
    const neckL: Point2D = {
      x: midS.x - ux * neckSpread - px * (shoulderW * 0.05),
      y: midS.y - uy * neckSpread - py * (shoulderW * 0.05),
    };
    const neckR: Point2D = {
      x: midS.x + ux * neckSpread - px * (shoulderW * 0.05),
      y: midS.y + uy * neckSpread - py * (shoulderW * 0.05),
    };

    // Expanded outer shoulder seam endpoints (captures full shoulder cap fabric)
    const shPad = shoulderW * 0.15;
    const shLift = shoulderW * 0.05;
    const shL: Point2D = {
      x: sL.x - ux * shPad - px * shLift,
      y: sL.y - uy * shPad - py * shLift,
    };
    const shR: Point2D = {
      x: sR.x + ux * shPad - px * shLift,
      y: sR.y + uy * shPad - py * shLift,
    };

    // Armpit fold points along the inner edge of the shoulder/torso seam
    const armpitDrop = torsoH * 0.26;
    const armpitInset = shoulderW * 0.03;
    const armpitL: Point2D = {
      x: sL.x + ux * armpitInset + px * armpitDrop,
      y: sL.y + uy * armpitInset + py * armpitDrop,
    };
    const armpitR: Point2D = {
      x: sR.x - ux * armpitInset + px * armpitDrop,
      y: sR.y - uy * armpitInset + py * armpitDrop,
    };

    // Real outer sleeve cuffs aligned to seller/buyer upper-arm vectors (shoulder -> elbow -> wrist)
    const buildSleeve = (
      side: 'left' | 'right',
      anchor: Point2D,
      elbow?: Point2D,
      wrist?: Point2D,
    ) => {
      const sign = side === 'left' ? -1 : 1;
      let dirX = ux * sign * 0.42 + px * 0.91;
      let dirY = uy * sign * 0.42 + py * 0.91;
      let armLen = shoulderW * 0.56;

      if (elbow) {
        const ePx = elbow.x * w;
        const ePy = elbow.y * h;
        let vx = ePx - anchor.x;
        let vy = ePy - anchor.y;
        if (wrist) {
          // Slightly blend wrist direction so bent arms drape sleeve cuffs naturally
          const wPx = wrist.x * w;
          const wPy = wrist.y * h;
          vx = vx * 0.85 + (wPx - ePx) * 0.15;
          vy = vy * 0.85 + (wPy - ePy) * 0.15;
        }
        const vLen = Math.hypot(vx, vy);
        if (vLen > shoulderW * 0.22) {
          dirX = vx / vLen;
          dirY = vy / vLen;
          armLen = Math.max(shoulderW * 0.4, Math.min(shoulderW * 0.82, vLen * 0.66));
        }
      }

      // Unit normal pointing toward the outer side of the sleeve
      let nx = -dirY;
      let ny = dirX;
      // Ensure normal faces outward from torso center
      const outDot = (nx * ux + ny * uy) * sign;
      if (outDot < 0) {
        nx = -nx;
        ny = -ny;
      }

      const cuffCenterX = anchor.x + dirX * armLen;
      const cuffCenterY = anchor.y + dirY * armLen;
      const halfCuff = shoulderW * 0.15;

      const cuffOuter: Point2D = {
        x: cuffCenterX + nx * halfCuff,
        y: cuffCenterY + ny * halfCuff,
      };
      const cuffInner: Point2D = {
        x: cuffCenterX - nx * halfCuff,
        y: cuffCenterY - ny * halfCuff,
      };
      // Angle relative to +Y axis (so canonical sleeve drawn vertically down rotates cleanly onto arm)
      const angle = Math.atan2(dirY, dirX) - Math.PI / 2;
      return { cuffOuter, cuffInner, angle, len: armLen };
    };

    const slL = buildSleeve('left', shL, pose.eL, pose.wL);
    const slR = buildSleeve('right', shR, pose.eR, pose.wR);

    // Waist & rounded bottom hem endpoints
    const waistT = 0.58;
    const ease = shoulderW * 0.06;
    const waistL: Point2D = {
      x: sL.x + (hL.x - sL.x) * waistT - ux * ease,
      y: sL.y + (hL.y - sL.y) * waistT - uy * ease,
    };
    const waistR: Point2D = {
      x: sR.x + (hR.x - sR.x) * waistT + ux * ease,
      y: sR.y + (hR.y - sR.y) * waistT + uy * ease,
    };

    const hemPad = shoulderW * 0.08;
    const hemDrop = torsoH * 0.07;
    const hemL: Point2D = {
      x: hL.x - ux * hemPad + px * hemDrop,
      y: hL.y - uy * hemPad + py * hemDrop,
    };
    const hemR: Point2D = {
      x: hR.x + ux * hemPad + px * hemDrop,
      y: hR.y + uy * hemPad + py * hemDrop,
    };
    const hemMid: Point2D = {
      x: (hemL.x + hemR.x) / 2 + px * (torsoH * 0.05),
      y: (hemL.y + hemR.y) / 2 + py * (torsoH * 0.05),
    };

    return {
      collarCenter,
      neckL,
      neckR,
      shL,
      shR,
      armpitL,
      armpitR,
      cuffOuterL: slL.cuffOuter,
      cuffInnerL: slL.cuffInner,
      cuffOuterR: slR.cuffOuter,
      cuffInnerR: slR.cuffInner,
      waistL,
      waistR,
      hemL,
      hemR,
      hemMid,
      shoulderAngle,
      shoulderW,
      torsoH,
      yawOffset,
      sleeveLAngle: slL.angle,
      sleeveLLen: slL.len,
      sleeveRAngle: slR.angle,
      sleeveRLen: slR.len,
    };
  }

  /**
   * Builds a clean anatomical torso cutout (no boxy sleeves attached) mapped into canonical 240x260
   * space, clipped tightly to the real collar/shoulder/armpit/waist/hem endpoints and optionally
   * intersected with the MediaPipe segmentation mask.
   */
  private extractTorsoToCanvas(
    video: HTMLVideoElement,
    vw: number,
    vh: number,
    ep: GarmentEndpoints,
    ctx: CanvasRenderingContext2D,
    applySegMask: boolean,
  ): boolean {
    const midS = { x: (ep.shL.x + ep.shR.x) / 2, y: (ep.shL.y + ep.shR.y) / 2 };
    const effectiveShW = Math.hypot(ep.shR.x - ep.shL.x, ep.shR.y - ep.shL.y);
    if (effectiveShW < 24 || ep.torsoH < 30) return false;

    const scaleX = (CANON_SHOULDER_W * 1.16) / effectiveShW;
    const scaleY = CANON_TORSO_H / ep.torsoH;
    const cos = Math.cos(-ep.shoulderAngle);
    const sin = Math.sin(-ep.shoulderAngle);

    const toCanon = (p: Point2D) => {
      const dx = p.x - midS.x;
      const dy = p.y - midS.y;
      return {
        x: CANON_MID_X + (dx * cos - dy * sin) * scaleX,
        y: CANON_TOP_Y + (dx * sin + dy * cos) * scaleY,
      };
    };

    const cCollar = toCanon(ep.collarCenter);
    const cNeckL = toCanon(ep.neckL);
    const cNeckR = toCanon(ep.neckR);
    const cShL = toCanon(ep.shL);
    const cShR = toCanon(ep.shR);
    const cArmL = toCanon(ep.armpitL);
    const cArmR = toCanon(ep.armpitR);
    const cWaistL = toCanon(ep.waistL);
    const cWaistR = toCanon(ep.waistR);
    const cHemL = toCanon(ep.hemL);
    const cHemR = toCanon(ep.hemR);
    const cHemMid = toCanon(ep.hemMid);

    const traceTorsoPath = () => {
      ctx.beginPath();
      ctx.moveTo(cShL.x, cShL.y);
      ctx.quadraticCurveTo(
        (cShL.x + cNeckL.x) / 2,
        Math.min(cShL.y, cNeckL.y) - 4,
        cNeckL.x,
        cNeckL.y,
      );
      ctx.quadraticCurveTo(cCollar.x, cCollar.y + 18, cNeckR.x, cNeckR.y);
      ctx.quadraticCurveTo(
        (cShR.x + cNeckR.x) / 2,
        Math.min(cShR.y, cNeckR.y) - 4,
        cShR.x,
        cShR.y,
      );
      // Curved shoulder cap down to armpit, tapered waist, rounded hem
      ctx.quadraticCurveTo(cShR.x + 2, (cShR.y + cArmR.y) / 2, cArmR.x, cArmR.y);
      ctx.quadraticCurveTo(cWaistR.x, cWaistR.y, cHemR.x, cHemR.y);
      ctx.quadraticCurveTo(cHemMid.x, cHemMid.y, cHemL.x, cHemL.y);
      ctx.quadraticCurveTo(cWaistL.x, cWaistL.y, cArmL.x, cArmL.y);
      ctx.quadraticCurveTo(cShL.x - 2, (cShL.y + cArmL.y) / 2, cShL.x, cShL.y);
      ctx.closePath();
    };

    ctx.save();
    ctx.clearRect(0, 0, CLOTH_W, CLOTH_H);
    traceTorsoPath();
    ctx.clip();

    ctx.translate(CANON_MID_X, CANON_TOP_Y);
    ctx.scale(scaleX, scaleY);
    ctx.rotate(-ep.shoulderAngle);
    ctx.translate(-midS.x, -midS.y);
    ctx.drawImage(video, 0, 0, vw, vh);
    ctx.restore();

    // Remove wall/background bleed using Seller's real-time segmentation silhouette.
    if (applySegMask && this.segMaskSoftCanvas) {
      ctx.save();
      ctx.globalCompositeOperation = 'destination-in';
      ctx.translate(CANON_MID_X, CANON_TOP_Y);
      ctx.scale(scaleX, scaleY);
      ctx.rotate(-ep.shoulderAngle);
      ctx.translate(-midS.x, -midS.y);
      ctx.drawImage(this.segMaskSoftCanvas, 0, 0, vw, vh);
      ctx.restore();
    }

    // Soft feather edge so torso blends cleanly with sleeves & Buyer's body.
    ctx.save();
    ctx.globalCompositeOperation = 'destination-out';
    ctx.strokeStyle = 'rgba(0,0,0,0.42)';
    ctx.lineWidth = 5.5;
    traceTorsoPath();
    ctx.stroke();
    ctx.restore();

    return true;
  }

  /**
   * Extracts an individual sleeve aligned along the upper-arm vector (shoulder -> cuff)
   * into a canonical 104x148 canvas so Buyer's arms animate sleeves independently.
   */
  private extractSleeveToCanvas(
    video: HTMLVideoElement,
    vw: number,
    vh: number,
    ep: GarmentEndpoints,
    side: 'left' | 'right',
    ctx: CanvasRenderingContext2D,
    applySegMask: boolean,
  ): boolean {
    const anchor = side === 'left' ? ep.shL : ep.shR;
    const cuffOuter = side === 'left' ? ep.cuffOuterL : ep.cuffOuterR;
    const cuffInner = side === 'left' ? ep.cuffInnerL : ep.cuffInnerR;
    const angle = side === 'left' ? ep.sleeveLAngle : ep.sleeveRAngle;
    const len = side === 'left' ? ep.sleeveLLen : ep.sleeveRLen;
    const cuffW = Math.hypot(cuffOuter.x - cuffInner.x, cuffOuter.y - cuffInner.y);
    if (len < 16 || cuffW < 10) return false;

    const canonAnchorX = SLEEVE_W / 2;
    const canonAnchorY = 20;
    const canonLen = 108;
    const canonHalfW = 36;
    const scaleX = (canonHalfW * 2) / Math.max(cuffW, 18);
    const scaleY = canonLen / len;

    const traceSleevePath = () => {
      ctx.beginPath();
      ctx.moveTo(canonAnchorX - canonHalfW * 0.96, canonAnchorY + 2);
      ctx.quadraticCurveTo(canonAnchorX, canonAnchorY - 22, canonAnchorX + canonHalfW * 0.96, canonAnchorY + 2);
      ctx.lineTo(canonAnchorX + canonHalfW * 0.88, canonAnchorY + canonLen);
      ctx.quadraticCurveTo(canonAnchorX, canonAnchorY + canonLen + 10, canonAnchorX - canonHalfW * 0.88, canonAnchorY + canonLen);
      ctx.closePath();
    };

    ctx.save();
    ctx.clearRect(0, 0, SLEEVE_W, SLEEVE_H);
    traceSleevePath();
    ctx.clip();

    ctx.translate(canonAnchorX, canonAnchorY);
    ctx.scale(scaleX, scaleY);
    ctx.rotate(-angle);
    ctx.translate(-anchor.x, -anchor.y);
    ctx.drawImage(video, 0, 0, vw, vh);
    ctx.restore();

    if (applySegMask && this.segMaskSoftCanvas) {
      ctx.save();
      ctx.globalCompositeOperation = 'destination-in';
      ctx.translate(canonAnchorX, canonAnchorY);
      ctx.scale(scaleX, scaleY);
      ctx.rotate(-angle);
      ctx.translate(-anchor.x, -anchor.y);
      ctx.drawImage(this.segMaskSoftCanvas, 0, 0, vw, vh);
      ctx.restore();
    }

    // Feather sleeve cuff & shoulder overlap seam
    ctx.save();
    ctx.globalCompositeOperation = 'destination-out';
    ctx.strokeStyle = 'rgba(0,0,0,0.48)';
    ctx.lineWidth = 5;
    traceSleevePath();
    ctx.stroke();
    ctx.restore();

    return true;
  }

  /**
   * Assembles torso + left/right sleeves into one transparent 240x260 garment cutout
   * for the Seller's live preview panel and the SSE fallback stream.
   */
  private composeSellerPreview(ep: GarmentEndpoints, ctx: CanvasRenderingContext2D) {
    if (!this.sellerClothCanvas) return;
    ctx.save();
    ctx.clearRect(0, 0, CLOTH_W, CLOTH_H);

    const drawSide = (sleeveCanvas: HTMLCanvasElement | null, side: 'left' | 'right') => {
      if (!sleeveCanvas) return;
      const sx = side === 'left' ? 54 : 186;
      const relAngle = (side === 'left' ? ep.sleeveLAngle : ep.sleeveRAngle) - ep.shoulderAngle;
      ctx.save();
      ctx.translate(sx, CANON_TOP_Y + 2);
      ctx.rotate(relAngle);
      ctx.drawImage(sleeveCanvas, 0, 0, SLEEVE_W, SLEEVE_H, -30, -14, 60, 86);
      ctx.restore();
    };

    drawSide(this.sellerSleeveLCanvas, 'left');
    drawSide(this.sellerSleeveRCanvas, 'right');
    ctx.drawImage(this.sellerClothCanvas, 0, 0);
    ctx.restore();
  }

  private sampleAverageLuminance(
    source: CanvasImageSource,
    sx: number,
    sy: number,
    sw: number,
    sh: number,
  ): number | null {
    if (!this.lumaSampleCtx || sw <= 2 || sh <= 2) return null;
    try {
      this.lumaSampleCtx.clearRect(0, 0, 24, 24);
      this.lumaSampleCtx.drawImage(source, sx, sy, sw, sh, 0, 0, 24, 24);
      const data = this.lumaSampleCtx.getImageData(0, 0, 24, 24).data;
      let sum = 0;
      let count = 0;
      for (let i = 0; i < data.length; i += 4) {
        if (data[i + 3] < 120) continue;
        sum += 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
        count++;
      }
      return count > 8 ? sum / count : null;
    } catch {
      return null;
    }
  }

  private updateAmbientLumaGain(
    clothSource: CanvasImageSource,
    buyerVideo: HTMLVideoElement,
    vw: number,
    vh: number,
    buyerEp: GarmentEndpoints,
  ) {
    const now = performance.now();
    if (now - this.lastLumaUpdateMs < 180) return;
    this.lastLumaUpdateMs = now;

    const clothLuma = this.sampleAverageLuminance(clothSource, 60, 60, 120, 140);
    const boxW = Math.min(vw, buyerEp.shoulderW * 0.8);
    const boxH = Math.min(vh, buyerEp.torsoH * 0.65);
    const cx = (buyerEp.shL.x + buyerEp.shR.x) / 2;
    const cy = (buyerEp.shL.y + buyerEp.shR.y) / 2 + buyerEp.torsoH * 0.35;
    const bx = Math.max(0, Math.min(vw - boxW, cx - boxW / 2));
    const by = Math.max(0, Math.min(vh - boxH, cy - boxH / 2));
    const buyerLuma = this.sampleAverageLuminance(buyerVideo, bx, by, boxW, boxH);

    if (clothLuma && buyerLuma && clothLuma > 18) {
      // Gently pull cloth luminance halfway toward Buyer's room lighting without washing out blacks/whites.
      const ratio = buyerLuma / clothLuma;
      const target = Math.max(0.78, Math.min(1.24, 1 + (ratio - 1) * 0.45));
      this.smoothedLumaGain = this.smoothedLumaGain * 0.78 + target * 0.22;
    }
  }

  /**
   * Warps Seller's torso (12 overlapping curved perspective strips) and independently rotated
   * left/right sleeves onto the Buyer's live body, with ambient lighting match, directional
   * contact shading, and Buyer segmentation mask clipping.
   */
  private drawWarpedGarmentOnBuyer(
    ctx: CanvasRenderingContext2D,
    torsoSource: CanvasImageSource,
    sleeveL: CanvasImageSource | null,
    sleeveR: CanvasImageSource | null,
    buyerEp: GarmentEndpoints,
    w: number,
    h: number,
  ) {
    const compCanvas = this.buyerCompositeCanvas;
    const compCtx = this.buyerCompositeCtx;
    if (!compCanvas || !compCtx) return;

    if (compCanvas.width !== w || compCanvas.height !== h) {
      compCanvas.width = w;
      compCanvas.height = h;
    }

    const fit = this.fitScale();
    const bSL = buyerEp.shL;
    const bSR = buyerEp.shR;
    const bHL = buyerEp.hemL;
    const bHR = buyerEp.hemR;

    const buyerShoulderW = Math.hypot(bSR.x - bSL.x, bSR.y - bSL.y) * fit;
    const buyerHipW = Math.max(
      Math.hypot(bHR.x - bHL.x, bHR.y - bHL.y) * fit,
      buyerShoulderW * 0.74,
    );
    const midS = { x: (bSL.x + bSR.x) / 2, y: (bSL.y + bSR.y) / 2 };
    const midH = { x: (bHL.x + bHR.x) / 2, y: (bHL.y + bHR.y) / 2 };
    const buyerTorsoH = Math.max(Math.hypot(midH.x - midS.x, midH.y - midS.y), buyerShoulderW * 1.05);
    if (buyerShoulderW < 24) return;

    const shoulderAngle = buyerEp.shoulderAngle;
    const hipAngle = Math.atan2(bHR.y - bHL.y, bHR.x - bHL.x);

    const scaleTopX = buyerShoulderW / (CANON_SHOULDER_W * 1.16);
    const scaleY = buyerTorsoH / CANON_TORSO_H;

    compCtx.save();
    compCtx.clearRect(0, 0, w, h);

    // 1. Independently wrapped sleeves following Buyer's live arm vectors.
    const drawSleeveOnBuyer = (sleeveSrc: CanvasImageSource | null, side: 'left' | 'right') => {
      if (!sleeveSrc) return;
      const anchor = side === 'left' ? buyerEp.shL : buyerEp.shR;
      const angle = side === 'left' ? buyerEp.sleeveLAngle : buyerEp.sleeveRAngle;
      const len = (side === 'left' ? buyerEp.sleeveLLen : buyerEp.sleeveRLen) * fit;
      const cuffW = buyerEp.shoulderW * 0.34 * fit;
      const drawW = cuffW * (SLEEVE_W / 72);
      const drawH = len * (SLEEVE_H / 108);
      const anchorOffX = (SLEEVE_W / 2) * (drawW / SLEEVE_W);
      const anchorOffY = 20 * (drawH / SLEEVE_H);

      compCtx.save();
      compCtx.translate(anchor.x, anchor.y);
      compCtx.rotate(angle);
      compCtx.drawImage(sleeveSrc, 0, 0, SLEEVE_W, SLEEVE_H, -anchorOffX, -anchorOffY, drawW, drawH);
      compCtx.restore();
    };

    drawSleeveOnBuyer(sleeveL, 'left');
    drawSleeveOnBuyer(sleeveR, 'right');

    // 2. Collar / upper shoulder cap (keeps neckline seated snugly on Buyer's collarbones).
    const capH = 48;
    compCtx.save();
    compCtx.translate(midS.x, midS.y);
    compCtx.rotate(shoulderAngle);
    compCtx.drawImage(
      torsoSource,
      0,
      0,
      CLOTH_W,
      capH,
      -CANON_MID_X * scaleTopX,
      -CANON_TOP_Y * scaleY,
      CLOTH_W * scaleTopX,
      (capH + 2.5) * scaleY,
    );
    compCtx.restore();

    // 3. 12 overlapping curved horizontal strips (shoulder->waist->hem taper + subtle yaw curve).
    const strips = 12;
    const startY = CANON_TOP_Y;
    const stripSrcH = (CLOTH_H - startY) / strips;
    const perpX = -Math.sin(shoulderAngle);
    const perpY = Math.cos(shoulderAngle);
    const alongX = Math.cos(shoulderAngle);
    const alongY = Math.sin(shoulderAngle);

    for (let i = 0; i < strips; i++) {
      const sy = startY + i * stripSrcH;
      const t = Math.min(1, (sy - startY) / CANON_TORSO_H);
      const tNext = Math.min(1, (sy + stripSrcH - startY) / CANON_TORSO_H);
      const tMid = (t + tNext) / 2;

      const curW = buyerShoulderW + (buyerHipW - buyerShoulderW) * tMid;
      const curScaleX = curW / (CANON_SHOULDER_W * 1.16);
      const curAngle = shoulderAngle + (hipAngle - shoulderAngle) * tMid;

      // Subtle cylindrical perspective wrap when turning left or right.
      const yawShift = Math.sin(tMid * Math.PI) * buyerEp.yawOffset * buyerShoulderW * 0.22;

      let cx: number;
      let cy: number;
      if (sy - startY <= CANON_TORSO_H) {
        cx = midS.x + (midH.x - midS.x) * t + alongX * yawShift;
        cy = midS.y + (midH.y - midS.y) * t + alongY * yawShift;
      } else {
        const extraY = (sy - startY - CANON_TORSO_H) * scaleY;
        cx = midH.x + perpX * extraY + alongX * yawShift;
        cy = midH.y + perpY * extraY + alongY * yawShift;
      }

      const drawW = CLOTH_W * curScaleX;
      const drawH = (stripSrcH + 3) * scaleY;

      compCtx.save();
      compCtx.translate(cx, cy);
      compCtx.rotate(curAngle);
      compCtx.drawImage(
        torsoSource,
        0,
        sy,
        CLOTH_W,
        Math.min(stripSrcH + 2.5, CLOTH_H - sy),
        -drawW / 2,
        0,
        drawW,
        drawH,
      );
      compCtx.restore();
    }

    // 4. Subtle directional contact shading for realistic fabric volume around sides & collar.
    compCtx.save();
    compCtx.globalCompositeOperation = 'source-atop';
    const sideGrad = compCtx.createLinearGradient(bSL.x, midS.y, bSR.x, midS.y);
    sideGrad.addColorStop(0, 'rgba(0, 0, 0, 0.22)');
    sideGrad.addColorStop(0.2, 'rgba(255, 255, 255, 0.05)');
    sideGrad.addColorStop(0.5, 'rgba(255, 255, 255, 0.08)');
    sideGrad.addColorStop(0.8, 'rgba(255, 255, 255, 0.03)');
    sideGrad.addColorStop(1, 'rgba(0, 0, 0, 0.24)');
    compCtx.fillStyle = sideGrad;
    compCtx.fillRect(0, 0, w, h);

    const collarGrad = compCtx.createLinearGradient(midS.x, midS.y - 12, midS.x, midS.y + buyerTorsoH * 0.28);
    collarGrad.addColorStop(0, 'rgba(0, 0, 0, 0.22)');
    collarGrad.addColorStop(1, 'rgba(0, 0, 0, 0)');
    compCtx.fillStyle = collarGrad;
    compCtx.fillRect(0, 0, w, h);
    compCtx.restore();

    // 5. Clip wrapped cloth to Buyer's real-time silhouette mask (prevents wall overhang).
    if (this.hasSegMask && this.segMaskSoftCanvas) {
      compCtx.save();
      compCtx.globalCompositeOperation = 'destination-in';
      compCtx.drawImage(this.segMaskSoftCanvas, 0, 0, w, h);
      compCtx.restore();
    }

    compCtx.restore();

    // Composite onto live camera frame with ambient lighting gain match.
    ctx.save();
    ctx.globalAlpha = 0.96;
    try {
      ctx.filter = `brightness(${this.smoothedLumaGain.toFixed(2)}) contrast(1.03)`;
    } catch {
      // Skip CSS filter if unsupported in canvas context.
    }
    ctx.drawImage(compCanvas, 0, 0, w, h);
    ctx.restore();
  }

  private drawGarmentOutline(
    ctx: CanvasRenderingContext2D,
    pose: PoseQuad,
    w: number,
    h: number,
    isSeller: boolean,
  ) {
    const ep = this.computeGarmentEndpoints(pose, w, h);
    if (!ep) return;

    const accent = isSeller ? 'rgba(16, 185, 129, 0.95)' : 'rgba(56, 189, 248, 0.9)';
    const fillTint = isSeller ? 'rgba(16, 185, 129, 0.11)' : 'rgba(56, 189, 248, 0.06)';
    const dotColor = isSeller ? '#10b981' : '#38bdf8';

    ctx.save();
    ctx.fillStyle = fillTint;
    ctx.strokeStyle = accent;
    ctx.lineWidth = isSeller ? 2.2 : 1.8;
    ctx.setLineDash([6, 4]);

    // Torso seam outline along actual cloth endpoints (collar, shoulders, armpits, waist, hem)
    ctx.beginPath();
    ctx.moveTo(ep.shL.x, ep.shL.y);
    ctx.quadraticCurveTo((ep.shL.x + ep.neckL.x) / 2, ep.neckL.y - 3, ep.neckL.x, ep.neckL.y);
    ctx.quadraticCurveTo(ep.collarCenter.x, ep.collarCenter.y + 12, ep.neckR.x, ep.neckR.y);
    ctx.quadraticCurveTo((ep.shR.x + ep.neckR.x) / 2, ep.neckR.y - 3, ep.shR.x, ep.shR.y);
    ctx.lineTo(ep.armpitR.x, ep.armpitR.y);
    ctx.quadraticCurveTo(ep.waistR.x, ep.waistR.y, ep.hemR.x, ep.hemR.y);
    ctx.quadraticCurveTo(ep.hemMid.x, ep.hemMid.y, ep.hemL.x, ep.hemL.y);
    ctx.quadraticCurveTo(ep.waistL.x, ep.waistL.y, ep.armpitL.x, ep.armpitL.y);
    ctx.closePath();
    if (isSeller) ctx.fill();
    ctx.stroke();

    // Left & right sleeve cuff outlines
    const drawSleeveOutline = (
      sh: Point2D,
      cOut: Point2D,
      cIn: Point2D,
      armpit: Point2D,
    ) => {
      ctx.beginPath();
      ctx.moveTo(sh.x, sh.y);
      ctx.lineTo(cOut.x, cOut.y);
      ctx.lineTo(cIn.x, cIn.y);
      ctx.lineTo(armpit.x, armpit.y);
      ctx.closePath();
      if (isSeller) ctx.fill();
      ctx.stroke();
    };
    drawSleeveOutline(ep.shL, ep.cuffOuterL, ep.cuffInnerL, ep.armpitL);
    drawSleeveOutline(ep.shR, ep.cuffOuterR, ep.cuffInnerR, ep.armpitR);

    // Endpoint anchor dots on every garment seam corner
    ctx.setLineDash([]);
    const primaryPts = [
      ep.collarCenter,
      ep.shL,
      ep.shR,
      ep.cuffOuterL,
      ep.cuffInnerL,
      ep.cuffOuterR,
      ep.cuffInnerR,
      ep.hemL,
      ep.hemR,
      ep.hemMid,
    ];
    const secondaryPts = [ep.neckL, ep.neckR, ep.armpitL, ep.armpitR, ep.waistL, ep.waistR];

    for (const pt of secondaryPts) {
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 4, 0, Math.PI * 2);
      ctx.fillStyle = dotColor;
      ctx.fill();
      ctx.strokeStyle = 'rgba(255,255,255,0.85)';
      ctx.lineWidth = 1.4;
      ctx.stroke();
    }
    for (const pt of primaryPts) {
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, isSeller ? 5.5 : 4.5, 0, Math.PI * 2);
      ctx.fillStyle = dotColor;
      ctx.fill();
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.8;
      ctx.stroke();
    }
    ctx.restore();
  }

  private drawSkeleton(ctx: CanvasRenderingContext2D, landmarks: NormalizedLandmark[]) {
    const drawingUtils = new DrawingUtils(ctx);
    const isSeller = this.role() === 'seller';
    drawingUtils.drawConnectors(landmarks, PoseLandmarker.POSE_CONNECTIONS, {
      color: isSeller ? 'rgba(16, 185, 129, 0.35)' : 'rgba(56, 189, 248, 0.35)',
      lineWidth: 1.5,
    });
    drawingUtils.drawLandmarks(landmarks, {
      radius: 2,
      color: isSeller ? 'rgba(52, 211, 153, 0.6)' : 'rgba(56, 189, 248, 0.6)',
      lineWidth: 1,
    });
  }

  private updateBuyerMeasurements(landmarks: NormalizedLandmark[], w: number, h: number) {
    const getPx = (lm: { x: number; y: number }) => ({ x: lm.x * w, y: lm.y * h });
    const calcDist = (p1: { x: number; y: number }, p2: { x: number; y: number }) =>
      Math.hypot(p1.x - p2.x, p1.y - p2.y);

    const lShoulder = getPx(landmarks[11]);
    const rShoulder = getPx(landmarks[12]);
    const lHip = getPx(landmarks[23]);
    const rHip = getPx(landmarks[24]);
    const lAnkle = getPx(landmarks[27]);
    const rAnkle = getPx(landmarks[28]);
    const nose = getPx(landmarks[0]);
    const lEye = getPx(landmarks[2]);
    const rEye = getPx(landmarks[5]);
    const lElbow = getPx(landmarks[13]);
    const lWrist = getPx(landmarks[15]);
    const rElbow = getPx(landmarks[14]);
    const rWrist = getPx(landmarks[16]);

    const shoulderWidth = calcDist(lShoulder, rShoulder);
    const midShoulder = { x: (lShoulder.x + rShoulder.x) / 2, y: (lShoulder.y + rShoulder.y) / 2 };
    const midHip = { x: (lHip.x + rHip.x) / 2, y: (lHip.y + rHip.y) / 2 };
    const midAnkle = { x: (lAnkle.x + rAnkle.x) / 2, y: (lAnkle.y + rAnkle.y) / 2 };
    const bodyLengthPx = calcDist(nose, midAnkle);
    const eyeDistPx = calcDist(lEye, rEye);
    const noseToLEye = calcDist(nose, lEye);
    const noseToREye = calcDist(nose, rEye);

    const faceRatio = noseToREye > 0 ? noseToLEye / noseToREye : 0;
    const isFacingForward = faceRatio > 0.7 && faceRatio < 1.3;
    const KNOWN_IPD_CM = 6.3;

    if (isFacingForward && eyeDistPx > 5) {
      const currentPixelsPerCm = eyeDistPx / KNOWN_IPD_CM;
      this.smoothedPixelsPerCm =
        this.smoothedPixelsPerCm === 0
          ? currentPixelsPerCm
          : this.smoothedPixelsPerCm * 0.95 + currentPixelsPerCm * 0.05;
    }

    const pixelsPerCm =
      this.smoothedPixelsPerCm > 0 ? this.smoothedPixelsPerCm : bodyLengthPx / (170 * 0.88);
    if (!Number.isFinite(pixelsPerCm) || pixelsPerCm <= 0) return;

    const clamp = (v: number, min: number, max: number) =>
      Math.max(min, Math.min(max, Math.round(v * 10) / 10));

    const actualHeightCm = bodyLengthPx / pixelsPerCm / 0.88;
    const shoulderCm = shoulderWidth / pixelsPerCm;
    const lArmPx = calcDist(lShoulder, lElbow) + calcDist(lElbow, lWrist);
    const rArmPx = calcDist(rShoulder, rElbow) + calcDist(rElbow, rWrist);
    const armLengthCm = (lArmPx + rArmPx) / 2 / pixelsPerCm;
    const torsoPx = calcDist(midShoulder, midHip);
    const torsoCm = torsoPx / pixelsPerCm;
    const legsPx = calcDist(midHip, midAnkle);
    const legsCm = legsPx / pixelsPerCm + actualHeightCm * 0.04;

    const nextMeasurements: BodyMeasurements = {
      height: clamp(actualHeightCm, 50, 260),
      shoulder: clamp(shoulderCm, 15, 90),
      arm: clamp(armLengthCm, 20, 120),
      torso: clamp(torsoCm, 20, 110),
      legs: clamp(legsCm, 30, 150),
    };

    this.ngZone.run(() => {
      this.measurements.set(nextMeasurements);
    });
    this.sendMeasurementsToRoom(nextMeasurements);
  }
}
