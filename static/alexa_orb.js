/**
 * MASH 3D Reactive AI Assistant Orb
 * Deep Navy Core surrounded by multiple flowing, translucent glowing rings
 * with Electric Cyan, Blue, Violet, and Magenta color ramps.
 * Fully reactive to Chatbot Lifecycle: IDLE, LISTENING, THINKING, RESPONDING, ERROR.
 */

class AlexaOrb3D {
  constructor(options = {}) {
    this.containerId = options.containerId || 'orb3DContainer';
    this.container = document.getElementById(this.containerId);
    
    // Assistant state: 'idle' | 'listening' | 'thinking' | 'responding' | 'error'
    this.state = options.initialState || 'idle';
    this.stateTimer = null;
    
    // Reduced motion accessibility
    this.reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    
    // Time & dynamics
    this.clock = new THREE.Clock();
    this.time = 0;
    this.pulseEnergy = 0;
    this.shockwave = 0;
    this.audioLevel = 0;
    
    // Smooth target parameters for state interpolation
    this.params = {
      coreScale: 1.0,
      coreTargetScale: 1.0,
      coreGlow: 1.0,
      coreTargetGlow: 1.0,
      ringSpeed: 0.7,
      ringTargetSpeed: 0.7,
      waveAmp: 0.08,
      targetWaveAmp: 0.08,
      colorMode: 0.0, // 0: Normal, 1: Cyan/Listening, 2: Magenta/Responding, 3: Amber/Error
      targetColorMode: 0.0
    };
    
    // Mouse Parallax
    this.mouse = { x: 0, y: 0, targetX: 0, targetY: 0 };

    if (this.container) {
      this.init();
    }
  }

  init() {
    const width = this.container.clientWidth || 400;
    const height = this.container.clientHeight || 400;

    // 1. Scene & Camera
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100);
    this.camera.position.set(0, 0, 7.2);

    // 2. WebGL Renderer with High-DPI support and transparency
    try {
      this.renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        powerPreference: 'high-performance'
      });
    } catch (e) {
      console.warn('WebGL not supported, using fallback visual.', e);
      this.renderFallback();
      return;
    }

    this.renderer.setSize(width, height);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.25;

    // Attach to DOM
    this.container.innerHTML = '';
    this.container.appendChild(this.renderer.domElement);
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    this.renderer.domElement.style.display = 'block';

    // 3. Lighting setup
    this.setupLighting();

    // 4. Build Core and Rings
    this.buildCore();
    this.buildRings();

    // 5. Events
    this.setupEvents();

    // 6. Animation loop
    this.animate = this.animate.bind(this);
    this.animId = requestAnimationFrame(this.animate);
  }

  setupLighting() {
    this.ambientLight = new THREE.AmbientLight(0x0a1435, 2.0);
    this.scene.add(this.ambientLight);

    // Cyan key light from top-left
    this.keyLight = new THREE.DirectionalLight(0x00f0ff, 2.5);
    this.keyLight.position.set(-4, 5, 4);
    this.scene.add(this.keyLight);

    // Violet / Magenta rim light from bottom-right
    this.rimLight = new THREE.DirectionalLight(0xd946ef, 3.2);
    this.rimLight.position.set(4, -4, -3);
    this.scene.add(this.rimLight);

    // Deep interior point light inside core
    this.corePointLight = new THREE.PointLight(0x38bdf8, 3.0, 8);
    this.scene.add(this.corePointLight);
  }

  buildCore() {
    this.coreGroup = new THREE.Group();
    this.scene.add(this.coreGroup);

    // A. Central Deep Navy Core Sphere
    const coreGeo = new THREE.SphereGeometry(1.5, 64, 64);
    
    // Custom Fresnel Shader Material for Deep Obsidian Navy with Glowing Rim
    const coreVertexShader = `
      varying vec3 vNormal;
      varying vec3 vPosition;
      varying vec3 vWorldNormal;
      varying vec3 vViewVec;

      void main() {
        vNormal = normalize(normalMatrix * normal);
        vPosition = position;
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        vViewVec = normalize(cameraPosition - worldPos.xyz);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `;

    const coreFragmentShader = `
      varying vec3 vNormal;
      varying vec3 vPosition;
      varying vec3 vWorldNormal;
      varying vec3 vViewVec;

      uniform float uTime;
      uniform float uGlow;
      uniform float uColorMode;
      uniform vec3 uKeyColor;
      uniform vec3 uRimColor;

      void main() {
        float fresnel = 1.0 - max(dot(vWorldNormal, vViewVec), 0.0);
        float rim = pow(fresnel, 2.8);
        float softRim = pow(fresnel, 1.5);

        // Base Deep Navy Core
        vec3 deepNavy = vec3(0.02, 0.04, 0.11);
        vec3 innerGlow = mix(vec3(0.04, 0.09, 0.28), vec3(0.12, 0.06, 0.25), sin(uTime * 1.5) * 0.5 + 0.5);

        // State Tint: Cyan for listening, Magenta for responding, Amber for error
        vec3 stateTint = uRimColor;
        if (uColorMode > 0.5 && uColorMode < 1.5) {
          stateTint = vec3(0.0, 0.95, 1.0); // Cyan Listening
        } else if (uColorMode >= 1.5 && uColorMode < 2.5) {
          stateTint = vec3(0.92, 0.25, 0.85); // Magenta Responding
        } else if (uColorMode >= 2.5) {
          stateTint = vec3(0.98, 0.55, 0.12); // Amber Error
        }

        vec3 col = deepNavy + innerGlow * 0.4;
        col += mix(uKeyColor, stateTint, 0.5) * softRim * 0.55 * uGlow;
        col += stateTint * rim * 1.4 * uGlow;

        // Subtle specular highlight on upper surface
        vec3 lightDir = normalize(vec3(-0.6, 0.8, 0.7));
        float spec = pow(max(dot(reflect(-lightDir, vNormal), vViewVec), 0.0), 32.0);
        col += vec3(0.6, 0.85, 1.0) * spec * 0.7;

        gl_FragColor = vec4(col, 0.96);
      }
    `;

    this.coreUniforms = {
      uTime: { value: 0 },
      uGlow: { value: 1.0 },
      uColorMode: { value: 0.0 },
      uKeyColor: { value: new THREE.Color(0x00f0ff) },
      uRimColor: { value: new THREE.Color(0x8b5cf6) }
    };

    this.coreMaterial = new THREE.ShaderMaterial({
      vertexShader: coreVertexShader,
      fragmentShader: coreFragmentShader,
      uniforms: this.coreUniforms,
      transparent: true
    });

    this.coreMesh = new THREE.Mesh(coreGeo, this.coreMaterial);
    this.coreGroup.add(this.coreMesh);

    // B. Inner Glowing Energy Nucleus
    const nucleusGeo = new THREE.SphereGeometry(1.0, 32, 32);
    this.nucleusMaterial = new THREE.MeshBasicMaterial({
      color: 0x1e3a8a,
      transparent: true,
      opacity: 0.4,
      blending: THREE.AdditiveBlending
    });
    this.nucleusMesh = new THREE.Mesh(nucleusGeo, this.nucleusMaterial);
    this.coreGroup.add(this.nucleusMesh);
  }

  buildRings() {
    this.ringsGroup = new THREE.Group();
    this.scene.add(this.ringsGroup);

    // Outer Translucent Flowing Curved Rings Configuration
    // Different orientations, radii, and speeds wrapping around the core in 3D
    const ringConfigs = [
      { radius: 2.25, tube: 0.048, rotX: 0.45, rotY: 0.35, rotZ: 0.1, speed: 1.0,  phase: 0.0 },
      { radius: 2.55, tube: 0.042, rotX: -0.65, rotY: 0.85, rotZ: 0.4, speed: -0.85, phase: 1.4 },
      { radius: 2.85, tube: 0.038, rotX: 1.15, rotY: -0.55, rotZ: 0.8, speed: 0.75, phase: 2.8 },
      { radius: 3.10, tube: 0.034, rotX: -0.25, rotY: -1.05, rotZ: -0.5, speed: -1.1, phase: 4.2 },
      { radius: 2.40, tube: 0.040, rotX: 0.85, rotY: 1.25, rotZ: -0.8, speed: 0.95, phase: 5.5 }
    ];

    // Ring Wave Vertex Shader: creates organic fluid wave undulation along ring length
    const ringVertexShader = `
      varying vec2 vUv;
      varying vec3 vNormal;
      varying vec3 vPosition;
      uniform float uTime;
      uniform float uSpeed;
      uniform float uWaveAmp;
      uniform float uPhase;

      void main() {
        vUv = uv;
        vNormal = normalize(normalMatrix * normal);
        
        // Fluid undulating wave displacement
        float angle = uv.x * 6.28318530718;
        float wave = sin(angle * 3.0 + uTime * uSpeed + uPhase) * cos(angle * 2.0 - uTime * 0.8);
        vec3 displaced = position + normal * wave * uWaveAmp;
        
        vPosition = displaced;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(displaced, 1.0);
      }
    `;

    // Ring Fragment Shader: smooth gradient across circumference (Cyan -> Electric Blue -> Violet -> Magenta)
    const ringFragmentShader = `
      varying vec2 vUv;
      varying vec3 vNormal;
      varying vec3 vPosition;
      uniform float uTime;
      uniform float uGlow;
      uniform float uColorMode;
      uniform float uSpeed;

      void main() {
        // Circumferential coordinate
        float u = fract(vUv.x + uTime * uSpeed * 0.08);

        // Palette Colors
        vec3 cyan    = vec3(0.00, 0.94, 1.00); // #00F0FF
        vec3 blue    = vec3(0.15, 0.45, 1.00); // #2563EB
        vec3 violet  = vec3(0.55, 0.36, 0.96); // #8B5CF6
        vec3 magenta = vec3(0.92, 0.27, 0.88); // #EC4899
        vec3 amber   = vec3(0.98, 0.60, 0.15); // #FB923C

        // Smooth 4-way gradient wrap
        vec3 baseGrad;
        if (u < 0.25) {
          baseGrad = mix(cyan, blue, u / 0.25);
        } else if (u < 0.50) {
          baseGrad = mix(blue, violet, (u - 0.25) / 0.25);
        } else if (u < 0.75) {
          baseGrad = mix(violet, magenta, (u - 0.50) / 0.25);
        } else {
          baseGrad = mix(magenta, cyan, (u - 0.75) / 0.25);
        }

        // State Shifts
        if (uColorMode > 0.5 && uColorMode < 1.5) {
          baseGrad = mix(baseGrad, cyan, 0.65); // Listening: strong cyan
        } else if (uColorMode >= 1.5 && uColorMode < 2.5) {
          baseGrad = mix(baseGrad, magenta, 0.55); // Responding: vibrant magenta
        } else if (uColorMode >= 2.5) {
          baseGrad = mix(baseGrad, amber, 0.85); // Error: amber highlight
        }

        // Energy pulse wave traveling around ring
        float pulse = pow(sin(u * 6.28318 + uTime * 2.5) * 0.5 + 0.5, 6.0);
        vec3 col = baseGrad + vec3(pulse * 0.45);

        // Tube edge soft transparency falloff
        float tubeEdge = abs(vUv.y - 0.5) * 2.0;
        float alpha = (1.0 - pow(tubeEdge, 2.5)) * 0.88 * uGlow;

        gl_FragColor = vec4(col, alpha);
      }
    `;

    this.rings = [];
    ringConfigs.forEach((cfg, idx) => {
      const geo = new THREE.TorusGeometry(cfg.radius, cfg.tube, 32, 160);
      
      const uniforms = {
        uTime: { value: 0 },
        uSpeed: { value: cfg.speed },
        uWaveAmp: { value: this.params.waveAmp },
        uPhase: { value: cfg.phase },
        uGlow: { value: 1.0 },
        uColorMode: { value: 0.0 }
      };

      const mat = new THREE.ShaderMaterial({
        vertexShader: ringVertexShader,
        fragmentShader: ringFragmentShader,
        uniforms: uniforms,
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        side: THREE.DoubleSide
      });

      const mesh = new THREE.Mesh(geo, mat);
      mesh.rotation.set(cfg.rotX, cfg.rotY, cfg.rotZ);

      const ringObj = {
        mesh: mesh,
        material: mat,
        uniforms: uniforms,
        config: cfg,
        baseRotX: cfg.rotX,
        baseRotY: cfg.rotY,
        baseRotZ: cfg.rotZ
      };

      this.rings.push(ringObj);
      this.ringsGroup.add(mesh);
    });
  }

  setupEvents() {
    // Pointer move parallax
    this.onPointerMove = (e) => {
      const rect = this.container.getBoundingClientRect();
      const x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      const y = -(((e.clientY - rect.top) / rect.height) * 2 - 1);
      this.mouse.targetX = x * 0.35;
      this.mouse.targetY = y * 0.35;
    };
    window.addEventListener('mousemove', this.onPointerMove);

    // Pointer click interaction (gentle energy pulse ripple)
    this.onClick = () => {
      this.poke();
    };
    this.container.addEventListener('click', this.onClick);

    // Window resize handler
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

  // =========================================================================
  // Assistant Lifecycle State Transitions
  // =========================================================================
  setState(newState, duration = null) {
    if (this.stateTimer) {
      clearTimeout(this.stateTimer);
      this.stateTimer = null;
    }

    this.state = newState;

    // Set target parameters per assistant state
    switch (newState) {
      case 'listening':
        this.params.ringTargetSpeed = 1.4;
        this.params.targetWaveAmp = 0.12;
        this.params.coreTargetScale = 1.04;
        this.params.coreTargetGlow = 1.35;
        this.params.targetColorMode = 1.0; // Cyan focus
        break;

      case 'thinking':
        this.params.ringTargetSpeed = 2.6;
        this.params.targetWaveAmp = 0.18;
        this.params.coreTargetScale = 1.06;
        this.params.coreTargetGlow = 1.6;
        this.params.targetColorMode = 0.5; // High-energy rapid spin
        this.pulseEnergy = 1.5;
        break;

      case 'responding':
        this.params.ringTargetSpeed = 2.0;
        this.params.targetWaveAmp = 0.22;
        this.params.coreTargetScale = 1.08;
        this.params.coreTargetGlow = 1.8;
        this.params.targetColorMode = 2.0; // Magenta / Cyan fluid undulation
        break;

      case 'error':
        this.params.ringTargetSpeed = 0.5;
        this.params.targetWaveAmp = 0.05;
        this.params.coreTargetScale = 0.96;
        this.params.coreTargetGlow = 1.2;
        this.params.targetColorMode = 3.0; // Amber / Red error
        // Automatically restore idle after 3.5s
        this.stateTimer = setTimeout(() => {
          this.setState('idle');
        }, 3500);
        break;

      case 'idle':
      default:
        this.params.ringTargetSpeed = this.reducedMotion ? 0.3 : 0.7;
        this.params.targetWaveAmp = this.reducedMotion ? 0.03 : 0.08;
        this.params.coreTargetScale = 1.0;
        this.params.coreTargetGlow = 1.0;
        this.params.targetColorMode = 0.0; // Balanced cyan/violet/magenta
        break;
    }

    // Optional duration-based auto-revert (e.g. for responding state fallback)
    if (duration && typeof duration === 'number' && duration > 0) {
      this.stateTimer = setTimeout(() => {
        this.setState('idle');
      }, duration);
    }
  }

  // Pointer Click Shockwave
  poke() {
    this.shockwave = 1.0;
    this.params.coreScale = 1.12;
    this.corePointLight.intensity = 5.0;
  }

  // Audio level hook (if voice input or TTS playback is active)
  setAudioLevel(amp) {
    this.audioLevel = Math.max(0, Math.min(1, amp));
  }

  // =========================================================================
  // 60FPS Render & Physics Loop
  // =========================================================================
  animate() {
    this.animId = requestAnimationFrame(this.animate);

    const delta = this.clock.getDelta();
    this.time += delta;

    // Smoothly interpolate parameters towards target state (Lerp)
    const lerpSpeed = delta * 3.8;
    this.params.coreScale += (this.params.coreTargetScale - this.params.coreScale) * lerpSpeed;
    this.params.coreGlow += (this.params.coreTargetGlow - this.params.coreGlow) * lerpSpeed;
    this.params.ringSpeed += (this.params.ringTargetSpeed - this.params.ringSpeed) * lerpSpeed;
    this.params.waveAmp += (this.params.targetWaveAmp - this.params.waveAmp) * lerpSpeed;
    this.params.colorMode += (this.params.targetColorMode - this.params.colorMode) * lerpSpeed;

    // Mouse Parallax Lerp
    this.mouse.x += (this.mouse.targetX - this.mouse.x) * (delta * 4.0);
    this.mouse.y += (this.mouse.targetY - this.mouse.y) * (delta * 4.0);

    // Shockwave decay
    if (this.shockwave > 0) {
      this.shockwave = Math.max(0, this.shockwave - delta * 2.2);
    }

    // 1. Core Animation (Subtle breathing + audio reactive pulse)
    const breathe = Math.sin(this.time * (this.state === 'responding' ? 3.2 : 1.4)) * 0.035;
    const audioExpansion = this.audioLevel * 0.15;
    const totalScale = (this.params.coreScale + breathe + audioExpansion + this.shockwave * 0.08);
    this.coreGroup.scale.set(totalScale, totalScale, totalScale);

    // Parallax tilt
    this.coreGroup.rotation.y = this.mouse.x * 0.4;
    this.coreGroup.rotation.x = -this.mouse.y * 0.4;

    // Update Core Uniforms
    if (this.coreUniforms) {
      this.coreUniforms.uTime.value = this.time;
      this.coreUniforms.uGlow.value = this.params.coreGlow + this.shockwave * 0.5;
      this.coreUniforms.uColorMode.value = this.params.colorMode;
    }

    // 2. Rings Animation
    const speedMultiplier = this.params.ringSpeed;
    this.ringsGroup.rotation.y = this.time * 0.15 * speedMultiplier + this.mouse.x * 0.5;
    this.ringsGroup.rotation.x = Math.sin(this.time * 0.2) * 0.1 - this.mouse.y * 0.5;

    this.rings.forEach((ring) => {
      // Individual ring rotation on multiple 3D axes
      ring.mesh.rotation.x = ring.baseRotX + Math.sin(this.time * 0.5 * ring.config.speed) * 0.15;
      ring.mesh.rotation.y = ring.baseRotY + this.time * 0.4 * ring.config.speed * speedMultiplier;
      ring.mesh.rotation.z = ring.baseRotZ + Math.cos(this.time * 0.3 * ring.config.speed) * 0.12;

      // Update Ring Shader Uniforms
      ring.uniforms.uTime.value = this.time;
      ring.uniforms.uSpeed.value = ring.config.speed * speedMultiplier;
      ring.uniforms.uWaveAmp.value = this.params.waveAmp + this.shockwave * 0.15 + this.audioLevel * 0.1;
      ring.uniforms.uGlow.value = this.params.coreGlow + this.shockwave * 0.6;
      ring.uniforms.uColorMode.value = this.params.colorMode;
    });

    // 3. Dynamic Point Lights
    this.corePointLight.intensity = 2.5 * this.params.coreGlow + this.shockwave * 3.0;

    // Render Scene
    this.renderer.render(this.scene, this.camera);
  }

  // Graceful WebGL Fallback Visual
  renderFallback() {
    this.container.innerHTML = `
      <div style="width: 100%; height: 100%; display: flex; align-items: center; justify-content: center;">
        <div style="width: 240px; height: 240px; border-radius: 50%; background: radial-gradient(circle at 35% 35%, #00f0ff 0%, #1e3a8a 45%, #050b20 80%); box-shadow: 0 0 50px rgba(0, 240, 255, 0.4); animation: orbPulse 4s ease-in-out infinite alternate;"></div>
      </div>
      <style>
        @keyframes orbPulse {
          0% { transform: scale(0.96); filter: brightness(0.95); }
          100% { transform: scale(1.04); filter: brightness(1.2); }
        }
      </style>
    `;
  }

  // Cleanup GPU resources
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

// Global hook
window.AlexaOrb3D = AlexaOrb3D;
