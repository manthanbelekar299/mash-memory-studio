/**
 * MASH Minimalist Reactive Core
 * Clean obsidian-navy glass sphere with a calm breathing halo and smooth state pulse.
 * Zero blobby vertex deformation or spiral clutter — designed to match a White / Black / Navy studio.
 */

class AlexaOrb3D {
  constructor(options = {}) {
    this.containerId = options.containerId || 'orb3DContainer';
    this.container = document.getElementById(this.containerId);

    this.state = options.initialState || 'idle';
    this.stateTimer = null;
    this.reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    this.clock = new THREE.Clock();
    this.time = 0;
    this.shockwave = 0;
    this.audioLevel = 0;

    this.params = {
      scale: 1.0,
      targetScale: 1.0,
      glow: 1.0,
      targetGlow: 1.0,
      pulseSpeed: 1.0,
      targetPulseSpeed: 1.0,
      colorMode: 0.0,
      targetColorMode: 0.0
    };

    this.mouse = { x: 0, y: 0, targetX: 0, targetY: 0 };

    if (this.container) {
      this.init();
    }
  }

  init() {
    const width = this.container.clientWidth || 300;
    const height = this.container.clientHeight || 260;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(35, width / height, 0.1, 100);
    this.camera.position.set(0, 0, 5.4);

    try {
      this.renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        powerPreference: 'high-performance'
      });
    } catch (e) {
      this.renderFallback();
      return;
    }

    this.renderer.setSize(width, height);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

    this.container.innerHTML = '';
    this.container.appendChild(this.renderer.domElement);
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    this.renderer.domElement.style.display = 'block';

    this.buildCalmAura();
    this.buildGlassSphere();
    this.setupEvents();

    this.animate = this.animate.bind(this);
    this.animId = requestAnimationFrame(this.animate);
  }

  buildCalmAura() {
    // Soft ambient navy/ice halo behind the sphere
    const geo = new THREE.PlaneGeometry(4.4, 4.4);
    this.auraUniforms = {
      uTime: { value: 0 },
      uGlow: { value: 1.0 },
      uColorMode: { value: 0.0 }
    };

    const mat = new THREE.ShaderMaterial({
      uniforms: this.auraUniforms,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      vertexShader: `
        varying vec2 vUv;
        void main() {
          vUv = uv;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        varying vec2 vUv;
        uniform float uTime;
        uniform float uGlow;
        uniform float uColorMode;

        void main() {
          vec2 p = (vUv - 0.5) * 2.0;
          float d = length(p);

          float glow = exp(-d * d * 4.5) * 0.42;
          float ringDist = abs(d - (0.56 + sin(uTime * 1.4) * 0.015));
          float softRing = exp(-ringDist * ringDist * 180.0) * 0.25;

          vec3 col = vec3(0.16, 0.42, 0.92);
          if (uColorMode > 0.5 && uColorMode < 1.5) {
            col = vec3(0.35, 0.68, 1.0);
          } else if (uColorMode >= 1.5 && uColorMode < 2.5) {
            col = vec3(0.75, 0.88, 1.0);
          } else if (uColorMode >= 2.5) {
            col = vec3(0.90, 0.30, 0.32);
          }

          float alpha = (glow + softRing) * uGlow;
          gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.6));
        }
      `
    });

    this.auraMesh = new THREE.Mesh(geo, mat);
    this.auraMesh.position.z = -0.5;
    this.scene.add(this.auraMesh);
  }

  buildGlassSphere() {
    this.coreGroup = new THREE.Group();
    this.scene.add(this.coreGroup);

    // Perfectly smooth sphere — no vertex deformation
    const geo = new THREE.SphereGeometry(1.05, 64, 64);

    this.coreUniforms = {
      uTime: { value: 0 },
      uGlow: { value: 1.0 },
      uColorMode: { value: 0.0 },
      uMouse: { value: new THREE.Vector2(0, 0) }
    };

    const mat = new THREE.ShaderMaterial({
      uniforms: this.coreUniforms,
      transparent: true,
      vertexShader: `
        varying vec3 vNormal;
        varying vec3 vViewVec;
        varying vec3 vPos;

        void main() {
          vec4 worldPos = modelMatrix * vec4(position, 1.0);
          vNormal = normalize(mat3(modelMatrix) * normal);
          vViewVec = normalize(cameraPosition - worldPos.xyz);
          vPos = position;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        varying vec3 vNormal;
        varying vec3 vViewVec;
        varying vec3 vPos;

        uniform float uTime;
        uniform float uGlow;
        uniform float uColorMode;
        uniform vec2 uMouse;

        void main() {
          vec3 N = normalize(vNormal);
          vec3 V = normalize(vViewVec);

          float ndotv = max(dot(N, V), 0.0);
          float fresnel = pow(1.0 - ndotv, 2.8);
          float rimEdge = pow(1.0 - ndotv, 5.2);

          // Smooth internal gradient (Obsidian Black -> Midnight Navy -> Cobalt)
          float gradY = clamp(vPos.y * 0.5 + 0.5, 0.0, 1.0);
          vec3 obsidian = vec3(0.02, 0.03, 0.06);
          vec3 deepNavy = vec3(0.06, 0.14, 0.34);
          vec3 cobalt   = vec3(0.18, 0.46, 0.96);
          vec3 iceWhite = vec3(0.92, 0.96, 1.00);

          if (uColorMode >= 2.5) {
            deepNavy = vec3(0.28, 0.06, 0.10);
            cobalt = vec3(0.90, 0.30, 0.32);
          }

          vec3 base = mix(obsidian, deepNavy, gradY * 0.75);

          // Subtle calm light sweep across glass surface
          float sweep = sin(vPos.x * 1.8 + vPos.y * 1.4 - uTime * 0.9) * 0.5 + 0.5;
          base += cobalt * pow(sweep, 3.0) * 0.16 * uGlow;

          // Clean Fresnel rim
          base += mix(cobalt, iceWhite, 0.45) * fresnel * 0.95 * uGlow;
          base += iceWhite * rimEdge * 0.85 * uGlow;

          // Soft top-left key specular highlight following gentle pointer parallax
          vec3 L = normalize(vec3(-0.55 + uMouse.x * 0.3, 0.82 + uMouse.y * 0.3, 0.75));
          vec3 H = normalize(L + V);
          float spec = pow(max(dot(N, H), 0.0), 64.0);
          base += iceWhite * spec * 0.65;

          gl_FragColor = vec4(base, 0.96);
        }
      `
    });

    this.coreMesh = new THREE.Mesh(geo, mat);
    this.coreGroup.add(this.coreMesh);
  }

  setupEvents() {
    this.onPointerMove = (e) => {
      const rect = this.container.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      const y = -(((e.clientY - rect.top) / rect.height) * 2 - 1);
      this.mouse.targetX = Math.max(-0.5, Math.min(0.5, x * 0.4));
      this.mouse.targetY = Math.max(-0.5, Math.min(0.5, y * 0.4));
    };
    window.addEventListener('mousemove', this.onPointerMove);

    this.onClick = () => this.poke();
    this.container.addEventListener('click', this.onClick);

    this.onResize = () => {
      if (!this.container || !this.renderer || !this.camera) return;
      const width = this.container.clientWidth;
      const height = this.container.clientHeight;
      if (width > 0 && height > 0) {
        this.camera.aspect = width / height;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(width, height);
      }
    };
    window.addEventListener('resize', this.onResize);
  }

  setState(newState, duration = null) {
    if (this.stateTimer) {
      clearTimeout(this.stateTimer);
      this.stateTimer = null;
    }

    this.state = newState;

    switch (newState) {
      case 'listening':
        this.params.targetScale = 1.03;
        this.params.targetGlow = 1.2;
        this.params.targetPulseSpeed = 1.4;
        this.params.targetColorMode = 1.0;
        break;
      case 'thinking':
        this.params.targetScale = 1.04;
        this.params.targetGlow = 1.35;
        this.params.targetPulseSpeed = 2.0;
        this.params.targetColorMode = 1.5;
        break;
      case 'responding':
        this.params.targetScale = 1.05;
        this.params.targetGlow = 1.4;
        this.params.targetPulseSpeed = 1.8;
        this.params.targetColorMode = 2.0;
        break;
      case 'error':
        this.params.targetScale = 0.97;
        this.params.targetGlow = 1.1;
        this.params.targetPulseSpeed = 0.8;
        this.params.targetColorMode = 3.0;
        this.stateTimer = setTimeout(() => this.setState('idle'), 3500);
        break;
      case 'idle':
      default:
        this.params.targetScale = 1.0;
        this.params.targetGlow = 1.0;
        this.params.targetPulseSpeed = this.reducedMotion ? 0.4 : 1.0;
        this.params.targetColorMode = 0.0;
        break;
    }

    if (duration && typeof duration === 'number' && duration > 0) {
      this.stateTimer = setTimeout(() => this.setState('idle'), duration);
    }
  }

  poke() {
    this.shockwave = 1.0;
  }

  setAudioLevel(amp) {
    this.audioLevel = Math.max(0, Math.min(1, amp));
  }

  animate() {
    this.animId = requestAnimationFrame(this.animate);

    const delta = Math.min(0.05, this.clock.getDelta());
    this.time += delta * this.params.pulseSpeed;

    const lerpSpeed = delta * 3.5;
    this.params.scale += (this.params.targetScale - this.params.scale) * lerpSpeed;
    this.params.glow += (this.params.targetGlow - this.params.glow) * lerpSpeed;
    this.params.pulseSpeed += (this.params.targetPulseSpeed - this.params.pulseSpeed) * lerpSpeed;
    this.params.colorMode += (this.params.targetColorMode - this.params.colorMode) * lerpSpeed;

    this.mouse.x += (this.mouse.targetX - this.mouse.x) * (delta * 4.0);
    this.mouse.y += (this.mouse.targetY - this.mouse.y) * (delta * 4.0);

    if (this.shockwave > 0) {
      this.shockwave = Math.max(0, this.shockwave - delta * 2.2);
    }

    const breathe = this.reducedMotion ? 0 : Math.sin(this.time * 1.4) * 0.018;
    const totalScale = this.params.scale + breathe + this.audioLevel * 0.08 + this.shockwave * 0.05;
    this.coreGroup.scale.set(totalScale, totalScale, totalScale);

    if (this.coreUniforms) {
      this.coreUniforms.uTime.value = this.time;
      this.coreUniforms.uGlow.value = this.params.glow + this.shockwave * 0.35;
      this.coreUniforms.uColorMode.value = this.params.colorMode;
      this.coreUniforms.uMouse.value.set(this.mouse.x, this.mouse.y);
    }

    if (this.auraUniforms) {
      this.auraUniforms.uTime.value = this.time;
      this.auraUniforms.uGlow.value = this.params.glow + this.shockwave * 0.3;
      this.auraUniforms.uColorMode.value = this.params.colorMode;
    }

    this.renderer.render(this.scene, this.camera);
  }

  renderFallback() {
    this.container.innerHTML = `
      <div style="width: 100%; height: 100%; display: flex; align-items: center; justify-content: center;">
        <div style="width: 150px; height: 150px; border-radius: 50%; background: radial-gradient(circle at 32% 30%, #e2e8f0 0%, #1d4ed8 38%, #05070c 85%); border: 1px solid rgba(255,255,255,0.18); box-shadow: 0 0 48px rgba(37, 99, 235, 0.3);"></div>
      </div>
    `;
  }

  destroy() {
    if (this.animId) cancelAnimationFrame(this.animId);
    if (this.stateTimer) clearTimeout(this.stateTimer);
    window.removeEventListener('mousemove', this.onPointerMove);
    window.removeEventListener('resize', this.onResize);

    if (this.renderer) {
      this.renderer.dispose();
      if (this.renderer.domElement && this.renderer.domElement.parentNode) {
        this.renderer.domElement.parentNode.removeChild(this.renderer.domElement);
      }
    }
  }
}

window.AlexaOrb3D = AlexaOrb3D;
