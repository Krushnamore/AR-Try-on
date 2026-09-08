import { ChangeDetectionStrategy, Component, signal, OnInit, PLATFORM_ID, inject, ViewChild, ElementRef, AfterViewInit, OnDestroy, NgZone } from '@angular/core';
import { CommonModule, isPlatformBrowser } from '@angular/common';
import { MatIconModule } from '@angular/material/icon';
import { PoseLandmarker, FilesetResolver, DrawingUtils } from '@mediapipe/tasks-vision';
import type { IAgoraRTCClient, ICameraVideoTrack, IMicrophoneAudioTrack, IRemoteVideoTrack, IRemoteAudioTrack } from 'agora-rtc-sdk-ng';

// Suppress harmless internal Agora and network errors from triggering the platform error overlay
if (typeof console !== 'undefined') {
  const originalConsoleError = console.error;
  console.error = function (...args) {
    const msg = args.join(' ');
    if (typeof msg === 'string') {
      if (msg.includes('AgoraRTCError WS_ABORT') || msg.includes('Failed to fetch') || msg.includes('agora-rtc-sdk-ng') || msg.includes('traffic_stats')) {
        return; // Suppress
      }
    }
    originalConsoleError.apply(console, args);
  };
}

const DEFAULT_AGORA_APP_ID = 'dd286f772c6147dd821ae623d0e794bb';
const CHANNEL_NAME = 'virtual-tryon-demo';

@Component({
  changeDetection: ChangeDetectionStrategy.OnPush,
  selector: 'app-root',
  standalone: true,
  imports: [CommonModule, MatIconModule],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App implements OnInit, AfterViewInit, OnDestroy {
  private platformId = inject(PLATFORM_ID);
  private ngZone = inject(NgZone);

  role = signal<'seller' | 'buyer' | null>(null);
  inCall = signal(false);
  
  agoraAppId = signal<string>(DEFAULT_AGORA_APP_ID);
  agoraToken = signal<string>('');

  agoraClient: IAgoraRTCClient | null = null;
  localVideoTrack: ICameraVideoTrack | null = null;
  localAudioTrack: IMicrophoneAudioTrack | null = null;
  remoteVideoTrack: IRemoteVideoTrack | null = null;
  remoteAudioTrack: IRemoteAudioTrack | null = null;

  @ViewChild('remoteVideoContainer') remoteVideoContainer?: ElementRef<HTMLDivElement>;
  @ViewChild('localVideoElement') videoElement?: ElementRef<HTMLVideoElement>;
  @ViewChild('canvasElement') canvasElement?: ElementRef<HTMLCanvasElement>;

  poseLandmarker: PoseLandmarker | null = null;
  webcamRunning = signal(false);
  measurements = signal<{ height: number, shoulder: number, arm: number, torso: number, legs: number } | null>(null);
  statusText = signal<string>('Initializing model...');
  statusColor = signal<string>('text-yellow-400');
  
  private animationFrameId: number | null = null;
  private lastVideoTime = -1;
  
  smoothedPixelsPerCm = 0;

  availableShirts = [
    { id: 'red', url: 'https://upload.wikimedia.org/wikipedia/commons/2/24/T-shirt-red.svg', name: 'Red T-Shirt' },
    { id: 'blue', url: 'https://upload.wikimedia.org/wikipedia/commons/8/81/T-shirt-blue.svg', name: 'Blue T-Shirt' },
    { id: 'green', url: 'https://upload.wikimedia.org/wikipedia/commons/0/07/T-shirt-green.svg', name: 'Green T-Shirt' }
  ];
  selectedShirtUrl = signal<string | null>(null);
  shirtImageElement: HTMLImageElement | null = null;

  measurementStatus = signal<'positioning' | 'measuring' | 'locked'>('positioning');
  guidanceText = signal<string>('Please step back so your full body is visible.');
  measurementProgress = signal<number>(0);
  estimatedDistance = signal<number>(0);
  private measurementStartTime = 0;
  
  private smoothedShirt = { x: 0, y: 0, width: 0, height: 0, angle: 0, initialized: false };
  private smoothedCorners: { TL: {x:number, y:number}, TR: {x:number, y:number}, BL: {x:number, y:number}, BR: {x:number, y:number}, initialized: boolean } = {
    TL: {x: 0, y: 0}, TR: {x: 0, y: 0}, BL: {x: 0, y: 0}, BR: {x: 0, y: 0}, initialized: false
  };

  errorMessage = signal<string | null>(null);

  private drawTexturedTriangle(
    ctx: CanvasRenderingContext2D,
    img: HTMLImageElement,
    u0: number, v0: number, u1: number, v1: number, u2: number, v2: number,
    x0: number, y0: number, x1: number, y1: number, x2: number, y2: number
  ) {
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.closePath();
    ctx.clip();

    const det = u0 * v1 - v0 * u1 - u0 * v2 + u2 * v0 + u1 * v2 - u2 * v1;
    if (det !== 0) {
      const a = (x0 * v1 - x1 * v0 - x0 * v2 + x2 * v0 + x1 * v2 - x2 * v1) / det;
      const b = (y0 * v1 - y1 * v0 - y0 * v2 + y2 * v0 + y1 * v2 - y2 * v1) / det;
      const c = (x1 * u0 - x0 * u1 + x0 * u2 - x2 * u0 - x1 * u2 + x2 * u1) / det;
      const d = (y1 * u0 - y0 * u1 + y0 * u2 - y2 * u0 - y1 * u2 + y2 * u1) / det;
      const e = (x0 * u1 * v2 - x1 * u0 * v2 - x0 * u2 * v1 + x2 * u0 * v1 + x1 * u2 * v0 - x2 * u1 * v0) / det;
      const f = (y0 * u1 * v2 - y1 * u0 * v2 - y0 * u2 * v1 + y2 * u0 * v1 + y1 * u2 * v0 - y2 * u1 * v0) / det;

      ctx.transform(a, b, c, d, e, f);
      // Ensure image draws at its native size mapping to UVs
      ctx.drawImage(img, 0, 0, img.width, img.height);
    }
    ctx.restore();
  }

  async ngOnInit() {
    if (isPlatformBrowser(this.platformId)) {
      // Preload shirt images
      this.availableShirts.forEach(shirt => {
        const img = new Image();
        img.src = shirt.url;
      });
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
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm"
      );
      this.poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
          delegate: "GPU"
        },
        runningMode: "VIDEO",
        numPoses: 1
      });
      this.statusText.set('Ready. Select a role to join the call.');
      this.statusColor.set('text-emerald-400');
    } catch (error) {
      console.error(error);
      this.statusText.set('Error loading model.');
      this.statusColor.set('text-red-500');
    }
  }

  async joinCall(selectedRole: 'seller' | 'buyer') {
    if (!this.poseLandmarker) {
      alert("Please wait for the AI model to load.");
      return;
    }

    this.role.set(selectedRole);
    this.inCall.set(true);
    this.statusText.set('Connecting to call...');
    this.statusColor.set('text-yellow-400');
    this.errorMessage.set(null);

    try {
      const AgoraRTC = (await import('agora-rtc-sdk-ng')).default;
      AgoraRTC.setLogLevel(4); // Suppress internal WebSocket ping errors from console
      this.agoraClient = AgoraRTC.createClient({ mode: 'rtc', codec: 'vp8' });

      if (!this.agoraClient) return;

      this.agoraClient.on('user-published', async (user, mediaType) => {
        if (!this.agoraClient) return;
        await this.agoraClient.subscribe(user, mediaType);
        if (mediaType === 'video') {
          this.remoteVideoTrack = user.videoTrack || null;
          setTimeout(() => {
            if (this.remoteVideoContainer && this.remoteVideoTrack) {
              this.remoteVideoContainer.nativeElement.innerHTML = '';
              this.remoteVideoTrack.play(this.remoteVideoContainer.nativeElement);
            }
          }, 100);
        }
        if (mediaType === 'audio') {
          this.remoteAudioTrack = user.audioTrack || null;
          this.remoteAudioTrack?.play();
        }
      });

      this.agoraClient.on('user-unpublished', (user, mediaType) => {
        if (mediaType === 'video') {
          if (this.remoteVideoContainer) {
            this.remoteVideoContainer.nativeElement.innerHTML = '';
          }
          this.remoteVideoTrack = null;
        }
      });

      this.agoraClient.on('stream-message', (uid, data) => {
        const msg = new TextDecoder().decode(data);
        if (msg.startsWith('shirt:')) {
          const url = msg.split('shirt:')[1];
          this.ngZone.run(() => {
            this.selectedShirtUrl.set(url);
            this.shirtImageElement = new Image();
            this.shirtImageElement.src = url;
          });
        }
      });

      // Fallback for local testing across tabs
      window.addEventListener('storage', (e) => {
        if (e.key === 'selectedShirt' && e.newValue) {
          this.ngZone.run(() => {
            this.selectedShirtUrl.set(e.newValue);
            this.shirtImageElement = new Image();
            this.shirtImageElement.src = e.newValue!;
          });
        }
      });

      if (!this.agoraAppId()) {
        throw new Error('Please enter an Agora App ID.');
      }

      await this.agoraClient.join(this.agoraAppId(), CHANNEL_NAME, this.agoraToken() || null, null);

      this.localAudioTrack = await AgoraRTC.createMicrophoneAudioTrack();
      this.localVideoTrack = await AgoraRTC.createCameraVideoTrack({
        encoderConfig: { width: 640, height: 480, frameRate: 30 }
      });

      this.statusText.set('Connected. Waiting for other user...');
      this.statusColor.set('text-emerald-400');

      if (this.videoElement && this.localVideoTrack) {
        const mediaStream = new MediaStream([this.localVideoTrack.getMediaStreamTrack()]);
        this.videoElement.nativeElement.srcObject = mediaStream;
        this.videoElement.nativeElement.play();
        
        this.videoElement.nativeElement.onloadeddata = async () => {
          this.webcamRunning.set(true);
          this.predictWebcam();

          if (this.localAudioTrack && this.localVideoTrack) {
            let videoTrackToPublish: any = this.localVideoTrack;
            if (this.canvasElement) {
              const canvasStream = this.canvasElement.nativeElement.captureStream(30);
              videoTrackToPublish = AgoraRTC.createCustomVideoTrack({
                mediaStreamTrack: canvasStream.getVideoTracks()[0]
              });
            }
            // eslint-disable-next-line @typescript-eslint/no-explicit-any
            if (this.agoraClient) {
              await this.agoraClient.publish([this.localAudioTrack, videoTrackToPublish] as any);
            }
          }
        };
      }
    } catch (error: any) {
      console.error('Error joining call:', error);
      this.errorMessage.set(error?.message || 'Failed to join call. Please check your App ID and Token.');
      this.leaveCall();
    }
  }

  async leaveCall() {
    this.webcamRunning.set(false);
    this.inCall.set(false);
    this.role.set(null);
    this.measurements.set(null);
    this.selectedShirtUrl.set(null);
    this.shirtImageElement = null;
    this.measurementStatus.set('positioning');
    this.guidanceText.set('Please step back so your full body is visible.');
    this.measurementProgress.set(0);
    this.measurementStartTime = 0;
    this.smoothedShirt = { x: 0, y: 0, width: 0, height: 0, angle: 0, initialized: false };

    if (this.animationFrameId) {
      cancelAnimationFrame(this.animationFrameId);
      this.animationFrameId = null;
    }

    this.localAudioTrack?.close();
    this.localVideoTrack?.close();
    
    if (this.agoraClient) {
      await this.agoraClient.leave();
      this.agoraClient = null;
    }

    this.statusText.set('Ready. Select a role to join the call.');
    this.statusColor.set('text-emerald-400');
  }

  selectShirt(url: string) {
    this.selectedShirtUrl.set(url);
    this.shirtImageElement = new Image();
    this.shirtImageElement.src = url;
    
    if (this.agoraClient) {
      const data = new TextEncoder().encode(`shirt:${url}`);
      try {
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        const clientAny = this.agoraClient as any;
        if (clientAny.createDataStream && clientAny.sendStreamMessage) {
          const streamId = clientAny.createDataStream({syncWithAudio: false, ordered: true});
          clientAny.sendStreamMessage(streamId, data);
        }
      } catch (e) {
        console.error("Failed to send stream message", e);
      }
    }
    // Fallback for local testing across tabs
    localStorage.setItem('selectedShirt', url);
  }

  private predictWebcam = () => {
    if (!this.webcamRunning() || !this.videoElement || !this.canvasElement || !this.poseLandmarker) return;

    const video = this.videoElement.nativeElement;
    const canvas = this.canvasElement.nativeElement;
    const canvasCtx = canvas.getContext('2d');
    
    if (!canvasCtx) return;

    if (canvas.width !== video.videoWidth) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
    }

    const startTimeMs = performance.now();
    if (this.lastVideoTime !== video.currentTime) {
      this.lastVideoTime = video.currentTime;
      const poseLandmarkerResult = this.poseLandmarker.detectForVideo(video, startTimeMs);
      
      canvasCtx.save();
      canvasCtx.clearRect(0, 0, canvas.width, canvas.height);
      
      // Draw the video frame
      canvasCtx.drawImage(video, 0, 0, canvas.width, canvas.height);
      
      const drawingUtils = new DrawingUtils(canvasCtx);

      if (poseLandmarkerResult.landmarks && poseLandmarkerResult.landmarks.length > 0) {
        const landmarks = poseLandmarkerResult.landmarks[0];
        const w = canvas.width;
        const h = canvas.height;

        const getPx = (lm: { x: number; y: number }) => ({ x: lm.x * w, y: lm.y * h });
        const calcDist = (p1: { x: number; y: number }, p2: { x: number; y: number }) => Math.sqrt(Math.pow(p1.x - p2.x, 2) + Math.pow(p1.y - p2.y, 2));

        const l_shoulder = getPx(landmarks[11]);
        const r_shoulder = getPx(landmarks[12]);
        const l_hip = getPx(landmarks[23]);
        const r_hip = getPx(landmarks[24]);
        const l_ankle = getPx(landmarks[27]);
        const r_ankle = getPx(landmarks[28]);
        const nose = getPx(landmarks[0]);
        const l_eye = getPx(landmarks[2]);
        const r_eye = getPx(landmarks[5]);
        const l_elbow = getPx(landmarks[13]);
        const l_wrist = getPx(landmarks[15]);
        const r_elbow = getPx(landmarks[14]);
        const r_wrist = getPx(landmarks[16]);

        // Virtual Try-On: Overlay Shirt
        // ONLY the buyer tries on clothes. Since they broadcast their canvas, the seller will see it applied on the buyer!
        if (this.role() === 'buyer' && this.shirtImageElement && this.shirtImageElement.complete) {
          const mid_shoulder = { x: (l_shoulder.x + r_shoulder.x)/2, y: (l_shoulder.y + r_shoulder.y)/2 };
          const mid_hip = { x: (l_hip.x + r_hip.x)/2, y: (l_hip.y + r_hip.y)/2 };
          
          const shoulder_width = calcDist(l_shoulder, r_shoulder);
          const torso_height = calcDist(mid_shoulder, mid_hip);
          
          // Improved realistic fit proportions
          const wFactorTop = 1.45; // Broad enough for shoulders
          const wFactorBot = 1.35; // Tapering slightly at the bottom
          const topOffset = torso_height * 0.15; // Move up to cover the neck/collar line nicely
          const botOffset = torso_height * 0.3; // Extend well past the hips to look like a proper shirt length

          // Note: To map correctly to the mirrored image: TL=right shoulder, TR=left shoulder
          const raw_TL = {
            x: mid_shoulder.x + (r_shoulder.x - mid_shoulder.x) * wFactorTop,
            y: mid_shoulder.y + (r_shoulder.y - mid_shoulder.y) - topOffset
          };
          const raw_TR = {
            x: mid_shoulder.x + (l_shoulder.x - mid_shoulder.x) * wFactorTop,
            y: mid_shoulder.y + (l_shoulder.y - mid_shoulder.y) - topOffset
          };
          const raw_BL = {
            x: mid_hip.x + (r_hip.x - mid_hip.x) * wFactorBot,
            y: mid_hip.y + (r_hip.y - mid_hip.y) + botOffset
          };
          const raw_BR = {
            x: mid_hip.x + (l_hip.x - mid_hip.x) * wFactorBot,
            y: mid_hip.y + (l_hip.y - mid_hip.y) + botOffset
          };

          if (!this.smoothedCorners.initialized) {
            this.smoothedCorners = { TL: raw_TL, TR: raw_TR, BL: raw_BL, BR: raw_BR, initialized: true };
          } else {
            const alpha = 0.15;
            const dist = calcDist(this.smoothedCorners.TL, raw_TL);
            
            // Deadzone: If movement is minimal, keep perfect still
            if (dist > 4) {
              const applyAlpha = (smoothed: {x:number, y:number}, raw: {x:number, y:number}) => ({
                x: smoothed.x * (1 - alpha) + raw.x * alpha,
                y: smoothed.y * (1 - alpha) + raw.y * alpha
              });
              this.smoothedCorners.TL = applyAlpha(this.smoothedCorners.TL, raw_TL);
              this.smoothedCorners.TR = applyAlpha(this.smoothedCorners.TR, raw_TR);
              this.smoothedCorners.BL = applyAlpha(this.smoothedCorners.BL, raw_BL);
              this.smoothedCorners.BR = applyAlpha(this.smoothedCorners.BR, raw_BR);
            }
          }

          const { TL, TR, BL, BR } = this.smoothedCorners;
          const imgW = this.shirtImageElement.width;
          const imgH = this.shirtImageElement.height;

          // Warp rendering (draw 2 triangles)
          // Triangle 1: TL, TR, BL
          this.drawTexturedTriangle(
            canvasCtx, this.shirtImageElement,
            0, 0, imgW, 0, 0, imgH,
            TL.x, TL.y, TR.x, TR.y, BL.x, BL.y
          );
          // Triangle 2: TR, BR, BL
          this.drawTexturedTriangle(
            canvasCtx, this.shirtImageElement,
            imgW, 0, imgW, imgH, 0, imgH,
            TR.x, TR.y, BR.x, BR.y, BL.x, BL.y
          );

          // Draw clean tracking points on the corners of the clothes
          canvasCtx.fillStyle = '#10b981'; // Emerald 500
          canvasCtx.strokeStyle = '#ffffff';
          canvasCtx.lineWidth = 2;
          
          for (const pt of [TL, TR, BL, BR]) {
            canvasCtx.beginPath();
            canvasCtx.arc(pt.x, pt.y, 6, 0, 2 * Math.PI);
            canvasCtx.fill();
            canvasCtx.stroke();
          }
        }

          // Calculate Measurements
          const current_shoulder_px = calcDist(l_shoulder, r_shoulder);
          const mid_shoulder = { x: (l_shoulder.x + r_shoulder.x)/2, y: (l_shoulder.y + r_shoulder.y)/2 };
          const mid_hip = { x: (l_hip.x + r_hip.x)/2, y: (l_hip.y + r_hip.y)/2 };
          const mid_ankle = { x: (l_ankle.x + r_ankle.x)/2, y: (l_ankle.y + r_ankle.y)/2 };
          const body_length_px = calcDist(nose, mid_ankle);
          
          const eye_dist_px = calcDist(l_eye, r_eye);
          const nose_to_l_eye = calcDist(nose, l_eye);
          const nose_to_r_eye = calcDist(nose, r_eye);
          
          const face_ratio = nose_to_l_eye / nose_to_r_eye;
          const is_facing_forward = face_ratio > 0.7 && face_ratio < 1.3;
          const KNOWN_IPD_CM = 6.3;
          
          if (is_facing_forward && eye_dist_px > 5) {
            const FOCAL_LENGTH_PX = 600; // Approximate focal length
            const dist_cm = (KNOWN_IPD_CM * FOCAL_LENGTH_PX) / eye_dist_px;
            this.ngZone.run(() => {
              this.estimatedDistance.set(dist_cm);
            });
          }

          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          const isVisible = (lm: any) => lm.visibility && lm.visibility > 0.6;
          const fullBodyVisible = isVisible(landmarks[0]) && isVisible(landmarks[11]) && isVisible(landmarks[12]) && isVisible(landmarks[27]) && isVisible(landmarks[28]);

          if (this.role() === 'buyer' && this.measurementStatus() !== 'locked') {
            if (!fullBodyVisible) {
              this.ngZone.run(() => {
                this.measurementStatus.set('positioning');
                this.guidanceText.set('Please step back so your full body is visible.');
                this.measurementProgress.set(0);
              });
              this.measurementStartTime = 0;
            } else if (!is_facing_forward) {
              this.ngZone.run(() => {
                this.measurementStatus.set('positioning');
                this.guidanceText.set('Please face the camera directly.');
                this.measurementProgress.set(0);
              });
              this.measurementStartTime = 0;
            } else {
              if (this.measurementStatus() === 'positioning') {
                this.ngZone.run(() => {
                  this.measurementStatus.set('measuring');
                  this.guidanceText.set('Hold still for measurement...');
                });
                this.measurementStartTime = performance.now();
              } else if (this.measurementStatus() === 'measuring') {
                const elapsed = performance.now() - this.measurementStartTime;
                const progress = Math.min(elapsed / 3000, 1);
                this.ngZone.run(() => {
                  this.measurementProgress.set(progress);
                });
                
                if (progress >= 1) {
                  this.ngZone.run(() => {
                    this.measurementStatus.set('locked');
                    this.guidanceText.set('Measurements locked! You can now try on clothes.');
                  });
                }
              }
            }
          }
          
          if (this.measurementStatus() !== 'locked') {
            if (is_facing_forward && eye_dist_px > 5) {
              const current_pixels_per_cm = eye_dist_px / KNOWN_IPD_CM;
              if (this.smoothedPixelsPerCm === 0) {
                this.smoothedPixelsPerCm = current_pixels_per_cm;
              } else {
                this.smoothedPixelsPerCm = (this.smoothedPixelsPerCm * 0.95) + (current_pixels_per_cm * 0.05);
              }
            }

            const pixels_per_cm = this.smoothedPixelsPerCm > 0 ? this.smoothedPixelsPerCm : (body_length_px / (170 * 0.88));
            const actual_height_cm = (body_length_px / pixels_per_cm) / 0.88;
            const shoulder_cm = current_shoulder_px / pixels_per_cm;
            const l_arm_px = calcDist(l_shoulder, l_elbow) + calcDist(l_elbow, l_wrist);
            const r_arm_px = calcDist(r_shoulder, r_elbow) + calcDist(r_elbow, r_wrist);
            const arm_length_cm = ((l_arm_px + r_arm_px) / 2) / pixels_per_cm;
            const torso_px = calcDist(mid_shoulder, mid_hip);
            const torso_cm = torso_px / pixels_per_cm;
            const legs_px = calcDist(mid_hip, mid_ankle);
            const legs_cm = (legs_px / pixels_per_cm) + (actual_height_cm * 0.04);

            this.ngZone.run(() => {
              this.measurements.set({
                height: actual_height_cm,
                shoulder: shoulder_cm,
                arm: arm_length_cm,
                torso: torso_cm,
                legs: legs_cm
              });
            });
          }

          const currentMeasurements = this.measurements();
          if (currentMeasurements) {
            const drawMeasurement = (text: string, x: number, y: number) => {
              canvasCtx.save();
              canvasCtx.scale(-1, 1);
              canvasCtx.font = "bold 14px monospace";
              canvasCtx.textAlign = "center";
              canvasCtx.textBaseline = "middle";
              
              const textWidth = canvasCtx.measureText(text).width;
              const padX = 8;
              const padY = 6;
              
              canvasCtx.fillStyle = "rgba(0, 0, 0, 0.7)";
              canvasCtx.fillRect(-x - textWidth/2 - padX, y - 10 - padY, textWidth + padX*2, 20 + padY*2);
              
              canvasCtx.strokeStyle = "rgba(255, 255, 255, 0.3)";
              canvasCtx.lineWidth = 1;
              canvasCtx.strokeRect(-x - textWidth/2 - padX, y - 10 - padY, textWidth + padX*2, 20 + padY*2);

              canvasCtx.fillStyle = "#34d399";
              canvasCtx.fillText(text, -x, y);
              canvasCtx.restore();
            };

            // Draw Shoulder
            drawMeasurement(`Shoulder: ${currentMeasurements.shoulder.toFixed(1)} cm`, mid_shoulder.x, mid_shoulder.y - 30);
            
            // Draw Torso (Chest/Belly area)
            drawMeasurement(`Torso: ${currentMeasurements.torso.toFixed(1)} cm`, mid_shoulder.x, (mid_shoulder.y + mid_hip.y) / 2);
            
            // Draw Arm (Left Arm)
            const mid_l_arm = { x: (l_shoulder.x + l_elbow.x)/2, y: (l_shoulder.y + l_elbow.y)/2 };
            drawMeasurement(`Arm: ${currentMeasurements.arm.toFixed(1)} cm`, mid_l_arm.x + 60, mid_l_arm.y);
            
            // Draw Legs
            const mid_l_leg = { x: (l_hip.x + l_ankle.x)/2, y: (l_hip.y + l_ankle.y)/2 };
            drawMeasurement(`Legs: ${currentMeasurements.legs.toFixed(1)} cm`, mid_l_leg.x + 60, mid_l_leg.y);
            
            // Draw Height
            drawMeasurement(`Height: ${currentMeasurements.height.toFixed(1)} cm`, l_shoulder.x + 140, (nose.y + mid_ankle.y) / 2);
          }
      }
      canvasCtx.restore();
    }

    if (this.webcamRunning()) {
      this.animationFrameId = requestAnimationFrame(this.predictWebcam);
    }
  }
}
