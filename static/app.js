/**
 * MASH • Agentic Memory Assistant
 * Modern AI Chatbot & Interactive Bubbles and Ropes Memory Simulation
 */

const API_BASE = window.location.origin.includes('8000') || window.location.origin.includes('5173')
  ? '' 
  : 'http://127.0.0.1:8000';

const state = {
  activeTab: 'chat',
  sidebarCollapsed: false,
  systemStatus: { ollama: false, mongo: false, model: 'llama3.2:latest' },
  chatMessages: [],
  allMemories: [],
  vaultFilter: 'all',
  vaultSearch: '',
  processingLogs: [],
  currentCollection: 'projects',
  graphNodes: [],
  graphEdges: [],
  graphZoom: 1,
  graphPanX: 0,
  graphPanY: 0,
  floatActive: true,
  isRecordingVoice: false,
  voiceCancelled: false
};

// ==========================================================================
// Initialization
// ==========================================================================
document.addEventListener('DOMContentLoaded', () => {
  // Restore sidebar state from localStorage
  const savedSidebar = localStorage.getItem('mash_sidebar_collapsed');
  if (savedSidebar === 'true') {
    state.sidebarCollapsed = true;
    const sidebar = document.getElementById('leftSidebar');
    if (sidebar) sidebar.classList.add('collapsed');
  }

  // Check reduced-motion preference
  if (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
    state.floatActive = false;
  }

  initChatInput();
  initHeaderActions();
  init3DOrb();
  initGraphSimulation();
  refreshStatus();
  setInterval(refreshStatus, 15000);
  loadMemories();
  loadGraph();
  loadTelemetry();
  if (document.getElementById('collectionsGrid')) {
    loadCollections('projects');
  }

  // Handle URL hash navigation
  window.addEventListener('hashchange', () => {
    const hash = window.location.hash.replace('#', '') || 'chat';
    switchTab(hash);
  });
  if (window.location.hash) {
    switchTab(window.location.hash.replace('#', ''));
  }
});

// ==========================================================================
// Sidebar Minimize / Collapse
// ==========================================================================
function toggleSidebar() {
  state.sidebarCollapsed = !state.sidebarCollapsed;
  const sidebar = document.getElementById('leftSidebar');
  if (sidebar) {
    sidebar.classList.toggle('collapsed', state.sidebarCollapsed);
    localStorage.setItem('mash_sidebar_collapsed', state.sidebarCollapsed);
  }
  setTimeout(resizeCanvas, 260);
}

function toggleFullscreen() {
  if (!document.fullscreenElement) {
    document.documentElement.requestFullscreen().catch(() => {});
  } else {
    document.exitFullscreen().catch(() => {});
  }
}

// ==========================================================================
// Tab Switching
// ==========================================================================
const TAB_TITLES = {
  chat: { title: 'MASH AI Agent', subtitle: 'Neural Memory • Grounded Recall' },
  graph: { title: 'Dynamic Memory Bubbles', subtitle: 'Floating Bubbles Connected by Elastic Ties & Ropes' },
  vault: { title: 'Memory Vault', subtitle: 'Persistent & Session Knowledge Records' },
  collections: { title: 'Projects & Docs', subtitle: 'Curated Knowledge Artifacts' },
  telemetry: { title: 'Telemetry & Logs', subtitle: 'Live Pipeline Audit Trail' }
};

// ==========================================================================
// AI Agent 3D Alexa Model Controls
// ==========================================================================
let alexaOrbInstance = null;

function init3DOrb() {
  const container = document.getElementById('orb3DContainer');
  if (container && window.AlexaOrb3D && !alexaOrbInstance) {
    alexaOrbInstance = new AlexaOrb3D({ containerId: 'orb3DContainer' });
  }
}

function toggleOrbFocus() {
  const container = document.getElementById('aiAgentContainer');
  const btn = document.getElementById('btnOrbFocus');
  if (!container) return;
  const isFocus = container.classList.toggle('orb-focus-mode');
  if (btn) {
    btn.classList.toggle('active', isFocus);
    btn.innerHTML = isFocus
      ? '<span class="btn-icon">💬</span> <span class="btn-text">Chat Stream</span>'
      : '<span class="btn-icon">🌌</span> <span class="btn-text">Orb Focus</span>';
  }
  setTimeout(() => {
    window.dispatchEvent(new Event('resize'));
  }, 350);
}

function interactWithOrb() {
  if (alexaOrbInstance) {
    alexaOrbInstance.poke();
  }
  const input = document.getElementById('chatInput');
  if (input) input.focus();
}

function setOrbState(status, duration = null) {
  if (alexaOrbInstance) {
    alexaOrbInstance.setState(status, duration);
  }
  const wrapper = document.getElementById('orbWrapper');
  if (wrapper) {
    wrapper.classList.remove('thinking', 'listening', 'responding');
    if (status !== 'idle') wrapper.classList.add(status);
  }
}

// ==========================================================================
// Right Utility Panel (Studio Assistant & Knowledge Stats)
// ==========================================================================
function toggleRightPanel() {
  const panel = document.getElementById('rightPanel');
  const btn = document.getElementById('btnRightPanel');
  if (!panel) return;
  const isHidden = panel.classList.toggle('hidden');
  if (btn) btn.classList.toggle('active', !isHidden);
  setTimeout(() => {
    window.dispatchEvent(new Event('resize'));
  }, 300);
}

function updateRightPanel() {
  // Update model name & status
  const modelText = document.getElementById('panelModelName');
  const liveBadge = document.getElementById('panelLiveBadge');
  const liveText = document.getElementById('panelLiveText');

  if (modelText) modelText.textContent = state.systemStatus.model || 'llama3.2:latest';
  if (liveBadge && liveText) {
    if (state.systemStatus.ollama) {
      liveBadge.className = 'assistant-badge';
      liveText.textContent = 'Online';
    } else {
      liveBadge.className = 'assistant-badge offline';
      liveText.textContent = 'Degraded';
    }
  }

  // Update classification stats
  const semantic = state.allMemories.filter(m => (m.memory_type || '').toLowerCase() === 'semantic').length;
  const episodic = state.allMemories.filter(m => (m.memory_type || '').toLowerCase() === 'episodic').length;
  const procedural = state.allMemories.filter(m => (m.memory_type || '').toLowerCase() === 'procedural').length;

  const semEl = document.getElementById('statSemanticCount');
  const epiEl = document.getElementById('statEpisodicCount');
  const proEl = document.getElementById('statProceduralCount');
  if (semEl) semEl.textContent = semantic;
  if (epiEl) epiEl.textContent = episodic;
  if (proEl) proEl.textContent = procedural;

  // Render recent memories list
  const listEl = document.getElementById('recentMemoriesList');
  if (!listEl) return;

  if (state.allMemories.length === 0) {
    listEl.innerHTML = '<div class="recent-empty-hint">No memories recorded yet. Start chatting to build long-term memory!</div>';
    return;
  }

  const recent = state.allMemories.slice(0, 4);
  listEl.innerHTML = recent.map(mem => {
    const type = (mem.memory_type || 'other').toLowerCase();
    const content = mem.content || mem.memory_text || mem.memory || '';
    const dateStr = mem.created_at ? new Date(mem.created_at).toLocaleDateString([], { month: 'short', day: 'numeric' }) : 'Recent';
    const cleanContent = formatMarkdown(content).replace(/<\/?[^>]+(>|$)/g, '');
    return `
      <div class="recent-memory-item" onclick="switchTab('vault')" title="View in Memory Vault">
        <div class="recent-memory-top">
          <span class="recent-memory-badge ${type}">${type}</span>
          <span class="recent-memory-time">${dateStr}</span>
        </div>
        <div class="recent-memory-content">${cleanContent}</div>
      </div>
    `;
  }).join('');
}

function switchTab(tabId) {
  state.activeTab = tabId;
  window.location.hash = tabId;

  document.querySelectorAll('.nav-item').forEach(item => {
    item.classList.toggle('active', item.dataset.tab === tabId);
  });

  document.querySelectorAll('.workspace-view').forEach(view => {
    view.classList.remove('active');
  });
  const target = document.getElementById(`view-${tabId}`);
  if (target) target.classList.add('active');

  const meta = TAB_TITLES[tabId] || { title: 'MASH', subtitle: '' };
  const titleEl = document.getElementById('pageTitle');
  if (titleEl) titleEl.textContent = meta.title;
  const subEl = document.getElementById('pageSubtitle');
  if (subEl) subEl.textContent = meta.subtitle;

  if (tabId === 'graph') {
    loadGraph();
    setTimeout(resizeCanvas, 50);
    setTimeout(resizeCanvas, 150);
  } else if (tabId === 'vault') {
    loadMemories();
  } else if (tabId === 'telemetry') {
    loadTelemetry();
  }
}

function loadRecentChatTopic(topic) {
  switchTab('chat');
  const input = document.getElementById('chatInput');
  if (input) {
    input.value = `Tell me about my ${topic} or help me plan it.`;
    handleChatSubmit();
  }
}

function clearChat() {
  state.chatMessages = [];
  const thread = document.getElementById('chatThread');
  if (thread) thread.innerHTML = '';
  const stage = document.getElementById('particleWaveStage');
  if (stage) stage.classList.remove('has-chat');
  setOrbState('idle');
}

function openSettingsModal() {
  const modal = document.getElementById('settingsModal');
  if (modal) modal.classList.add('open');
}

function closeModal(id) {
  const modal = document.getElementById(id);
  if (modal) modal.classList.remove('open');
}

// ==========================================================================
// System Health & Service Indicators
// ==========================================================================
async function refreshStatus() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (res.ok) {
      const data = await res.json();
      state.systemStatus.ollama = data.ollama?.status === 'connected';
      state.systemStatus.mongo = data.mongodb?.status === 'connected';
      state.systemStatus.mongoFallback = !!data.mongodb?.fallback_active;
      state.systemStatus.model = data.ollama?.model_used || 'llama3.2:latest';
      state.systemStatus.dbName = data.mongodb?.db_name || 'agentic_memory';
      updateStatusBadges();
      return;
    }
  } catch (err) {}

  state.systemStatus.ollama = false;
  state.systemStatus.mongo = false;
  state.systemStatus.mongoFallback = false;
  updateStatusBadges();
}

function updateStatusBadges() {
  const isOllama = !!state.systemStatus.ollama;
  const isMongo = !!state.systemStatus.mongo;
  const isMongoFallback = !!state.systemStatus.mongoFallback;
  const isDbAvailable = isMongo || isMongoFallback;
  const mongoStatusLabel = isMongo ? 'Connected' : (isMongoFallback ? 'Local Vault' : 'Offline');
  const modelName = state.systemStatus.model || 'llama3.2:latest';
  const cleanModel = modelName.replace(':latest', '');
  const dbName = state.systemStatus.dbName || 'agentic_memory';

  // 1. Top Bar MongoDB Pill
  const topMongoPill = document.getElementById('topMongoPill');
  const topMongoDot = document.getElementById('topMongoDot');
  const topMongoText = document.getElementById('topMongoText');
  if (topMongoPill) {
    topMongoPill.className = isDbAvailable ? 'top-conn-pill connected' : 'top-conn-pill offline';
    topMongoPill.title = isMongo ? `MongoDB Database Connected (${dbName})` : (isMongoFallback ? `Local SQLite Vault Active (${dbName})` : 'MongoDB Disconnected');
  }
  if (topMongoDot) {
    topMongoDot.className = isDbAvailable ? 'conn-status-dot green' : 'conn-status-dot red';
  }
  if (topMongoText) {
    topMongoText.textContent = mongoStatusLabel;
  }

  // 2. Top Bar Ollama Pill
  const topOllamaPill = document.getElementById('topOllamaPill');
  const topOllamaDot = document.getElementById('topOllamaDot');
  const topOllamaText = document.getElementById('topOllamaText');
  const topOllamaModelTag = document.getElementById('topOllamaModelTag');
  if (topOllamaPill) {
    topOllamaPill.className = isOllama ? 'top-conn-pill connected' : 'top-conn-pill offline';
    topOllamaPill.title = isOllama ? `Ollama Active (${modelName})` : 'Ollama Offline';
  }
  if (topOllamaDot) {
    topOllamaDot.className = isOllama ? 'conn-status-dot cyan' : 'conn-status-dot red';
  }
  if (topOllamaText) {
    topOllamaText.textContent = isOllama ? 'Connected' : 'Offline';
  }
  if (topOllamaModelTag) {
    topOllamaModelTag.textContent = cleanModel;
  }

  // 3. Right Panel Connected Services Cards
  const sideMongoDot = document.getElementById('sideMongoDot');
  const sideMongoLabel = document.getElementById('sideMongoLabel');
  const panelMongoBadge = document.getElementById('panelMongoBadge');
  const sideMongoDbName = document.getElementById('sideMongoDbName');

  if (sideMongoDot) sideMongoDot.className = isDbAvailable ? 'status-dot-mini connected' : 'status-dot-mini offline';
  if (sideMongoLabel) sideMongoLabel.textContent = mongoStatusLabel;
  if (panelMongoBadge) panelMongoBadge.className = isDbAvailable ? 'service-card-badge connected' : 'service-card-badge offline';
  if (sideMongoDbName) sideMongoDbName.textContent = isDbAvailable ? dbName : 'Unavailable';

  const sideOllamaDot = document.getElementById('sideOllamaDot');
  const sideOllamaLabel = document.getElementById('sideOllamaLabel');
  const panelOllamaBadge = document.getElementById('panelOllamaBadge');
  const sideOllamaModel = document.getElementById('sideOllamaModel');

  if (sideOllamaDot) sideOllamaDot.className = isOllama ? 'status-dot-mini connected' : 'status-dot-mini offline';
  if (sideOllamaLabel) sideOllamaLabel.textContent = isOllama ? 'Connected' : 'Offline';
  if (panelOllamaBadge) panelOllamaBadge.className = isOllama ? 'service-card-badge connected' : 'service-card-badge offline';
  if (sideOllamaModel) sideOllamaModel.textContent = isOllama ? modelName : 'Unavailable';

  // 4. Settings Modal Badges
  const settingsModelBadge = document.getElementById('settingsModelBadge');
  if (settingsModelBadge) settingsModelBadge.textContent = modelName;

  updateRightPanel();
}

// ==========================================================================
// Normal Chatbot Interface
// ==========================================================================
function initChatInput() {
  const input = document.getElementById('chatInput');
  if (!input) return;

  // Multiline auto-expand
  input.addEventListener('input', () => {
    input.style.height = 'auto';
    input.style.height = Math.min(input.scrollHeight, 140) + 'px';
    if (input.value.trim().length > 0) {
      setOrbState('listening');
    }
  });

  input.addEventListener('focus', () => {
    setOrbState('listening');
  });

  input.addEventListener('blur', () => {
    if (!input.value.trim() && !state.isThinking) {
      setOrbState('idle');
    }
  });

  // Enter to send, Shift+Enter for newline
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleChatSubmit();
    }
  });

  // File attachment into composer
  const attachBtn = document.getElementById('btnAttachment');
  const fileInput = document.getElementById('chatFileInput');
  if (attachBtn && fileInput) {
    attachBtn.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      try {
        const text = await file.text();
        const snippet = text.slice(0, 6000);
        const prefix = input.value.trim() ? `${input.value.trim()}\n\n` : '';
        input.value = `${prefix}[Attached: ${file.name}]\n${snippet}`;
        input.style.height = 'auto';
        input.style.height = Math.min(input.scrollHeight, 140) + 'px';
        input.focus();
      } catch (err) {
        console.error('Failed to read attachment:', err);
      } finally {
        fileInput.value = '';
      }
    });
  }
}

function initHeaderActions() {
  const notifBtn = document.getElementById('btnNotifications');
  if (notifBtn) {
    notifBtn.addEventListener('click', () => switchTab('telemetry'));
  }
  const themeBtn = document.getElementById('btnThemeToggle');
  if (themeBtn) {
    themeBtn.addEventListener('click', () => {
      document.body.classList.toggle('high-contrast-studio');
    });
  }
}

// ==========================================================================
// Voice Subsystem (STT with faster-whisper)
// ==========================================================================
let voiceMediaRecorder = null;
let voiceAudioChunks = [];
let voiceStream = null;

async function toggleVoiceRecording() {
  if (state.isRecordingVoice) {
    stopVoiceRecording();
  } else {
    await startVoiceRecording();
  }
}

async function startVoiceRecording() {
  const micBtn = document.getElementById('btnVoiceInput');
  const banner = document.getElementById('voiceStatusBanner');
  const bannerText = document.getElementById('voiceStatusText');

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    alert("Microphone access is not supported by your browser environment.");
    return;
  }

  try {
    voiceStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    console.error("Microphone permission error:", err);
    alert("Microphone access was denied or is unavailable. Please grant microphone permissions in your browser.");
    return;
  }

  voiceAudioChunks = [];
  try {
    const mimeType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
      ? 'audio/webm;codecs=opus'
      : (MediaRecorder.isTypeSupported('audio/webm') ? 'audio/webm' : 'audio/ogg');

    voiceMediaRecorder = new MediaRecorder(voiceStream, { mimeType });
  } catch (err) {
    voiceMediaRecorder = new MediaRecorder(voiceStream);
  }

  voiceMediaRecorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) {
      voiceAudioChunks.push(e.data);
    }
  };

  voiceMediaRecorder.onstop = async () => {
    if (voiceStream) {
      voiceStream.getTracks().forEach(t => t.stop());
      voiceStream = null;
    }

    if (state.voiceCancelled) {
      state.voiceCancelled = false;
      resetVoiceUI();
      return;
    }

    const audioBlob = new Blob(voiceAudioChunks, { type: voiceMediaRecorder.mimeType || 'audio/webm' });
    if (audioBlob.size < 150) {
      resetVoiceUI();
      return;
    }

    // Set transcribing UI state
    if (micBtn) {
      micBtn.className = 'composer-icon-btn transcribing';
      micBtn.title = 'Transcribing with faster-whisper...';
    }
    if (banner) {
      banner.style.display = 'flex';
      banner.className = 'voice-status-banner transcribing';
      if (bannerText) bannerText.textContent = 'Transcribing speech with faster-whisper...';
    }
    setOrbState('thinking');

    try {
      const formData = new FormData();
      formData.append('file', audioBlob, 'mic_recording.webm');

      const res = await fetch(`${API_BASE}/voice/transcribe`, {
        method: 'POST',
        body: formData
      });

      if (res.ok) {
        const data = await res.json();
        if (data.success && data.text) {
          const input = document.getElementById('chatInput');
          if (input) {
            const currentVal = input.value.trim();
            input.value = currentVal ? `${currentVal} ${data.text}` : data.text;
            input.style.height = 'auto';
            input.style.height = Math.min(input.scrollHeight, 140) + 'px';
            input.focus();
          }
          setOrbState('responding', 2500);
        } else {
          console.warn("Transcription returned no text:", data.error);
          setOrbState('idle');
        }
      }
    } catch (err) {
      console.error("Transcription network error:", err);
      setOrbState('error', 2500);
    } finally {
      resetVoiceUI();
    }
  };

  voiceMediaRecorder.start(250);
  state.isRecordingVoice = true;

  if (micBtn) {
    micBtn.className = 'composer-icon-btn recording';
    micBtn.title = 'Listening... Click to stop recording';
  }
  if (banner) {
    banner.style.display = 'flex';
    banner.className = 'voice-status-banner';
    if (bannerText) bannerText.textContent = 'Listening to your voice... Speak now';
  }
  setOrbState('listening');
}

function stopVoiceRecording() {
  if (voiceMediaRecorder && voiceMediaRecorder.state !== 'inactive') {
    voiceMediaRecorder.stop();
  }
  state.isRecordingVoice = false;
}

function cancelVoiceRecording() {
  state.voiceCancelled = true;
  stopVoiceRecording();
  resetVoiceUI();
  setOrbState('idle');
}

function resetVoiceUI() {
  state.isRecordingVoice = false;
  const micBtn = document.getElementById('btnVoiceInput');
  const banner = document.getElementById('voiceStatusBanner');

  if (micBtn) {
    micBtn.className = 'composer-icon-btn';
    micBtn.title = 'Voice Input: Speak with Microphone';
  }
  if (banner) {
    banner.style.display = 'none';
    banner.className = 'voice-status-banner';
  }
}

function formatMarkdown(text) {
  if (!text) return '';
  let safe = text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  // Code blocks
  safe = safe.replace(/```([a-z0-9_-]*)\n([\s\S]*?)```/g, '<pre><code>$2</code></pre>');
  // Inline code
  safe = safe.replace(/`([^`]+)`/g, '<code>$1</code>');
  // Bold
  safe = safe.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  // Bullet lists
  safe = safe.replace(/^\s*[\*\-]\s+(.+)$/gm, '<li>$1</li>');
  safe = safe.replace(/(<li>.*<\/li>)/s, '<ul>$1</ul>');
  // Paragraphs
  safe = safe.replace(/\n\n+/g, '</p><p>');
  safe = safe.replace(/\n/g, '<br>');
  return `<p>${safe}</p>`;
}

async function handleChatSubmit(e) {
  if (e) e.preventDefault();
  const input = document.getElementById('chatInput');
  const sendBtn = document.getElementById('chatSendBtn');
  const text = input.value.trim();
  if (!text) return;

  const welcome = document.getElementById('chatWelcomeCard');
  if (welcome) welcome.style.display = 'none';

  appendChatMessage('user', text);
  input.value = '';
  input.style.height = 'auto';

  // State: thinking & pulsing 3D model
  state.isThinking = true;
  setOrbState('thinking');

  // Disabled loading state
  if (sendBtn) sendBtn.disabled = true;
  const typingId = appendChatMessage('assistant', 'MASH is recalling memories and thinking…', true);

  try {
    const res = await fetch(`${API_BASE}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        content: text,
        user_id: 'default_user'
      })
    });

    if (res.ok) {
      const data = await res.json();
      removeChatMessage(typingId);
      appendChatMessage('assistant', data.response, false, data);

      state.isThinking = false;
      // 3D Alexa Voice Wave Reactive Mode!
      setOrbState('responding', 5000);

      if (data.memory_processing) {
        state.processingLogs.unshift({
          timestamp: new Date().toISOString(),
          input: text,
          memory_type: data.memory_processing.memory_type || 'N/A',
          importance_score: data.memory_processing.importance_score,
          persistence_score: data.memory_processing.persistence_score,
          usefulness_score: data.memory_processing.usefulness_score,
          final_score: data.memory_processing.final_score,
          decision: data.memory_processing.decision || 'N/A',
          stored: data.memory_processing.stored || false
        });
        renderTelemetryLogs();
        loadMemories();
      }
      return;
    }
  } catch (err) {
    console.error('Chat error:', err);
    setOrbState('error', 3500);
  } finally {
    if (sendBtn) sendBtn.disabled = false;
  }

  // Local fallback response
  setTimeout(() => {
    removeChatMessage(typingId);
    if (sendBtn) sendBtn.disabled = false;
    state.isThinking = false;
    setOrbState('responding', 5000);
    handleLocalFallbackResponse(text);
  }, 500);
}

function handleLocalFallbackResponse(text) {
  const isPersonal = /\b(i am|my|i like|i prefer|favorite|remember)\b/i.test(text);
  const isTemp = /\b(right now|today|eating|drinking|currently)\b/i.test(text);

  let memType = isTemp ? 'EPISODIC' : (isPersonal ? 'SEMANTIC' : 'OTHER');
  let decision = (!isTemp && isPersonal) ? 'LONG_TERM' : 'TEMPORARY';
  let imp = isPersonal ? 0.85 : 0.40;
  let pers = isTemp ? 0.20 : 0.85;
  let use = 0.80;
  let finalScore = Number((imp * 0.35 + pers * 0.35 + use * 0.30).toFixed(2));

  const fallbackMem = {
    id: `mem_${Date.now()}`,
    content: text,
    memory_type: memType.toLowerCase(),
    importance: imp,
    persistence: pers,
    usefulness: use,
    relevance: finalScore,
    created_at: new Date().toISOString()
  };

  state.allMemories.unshift(fallbackMem);

  const meta = {
    memory_processing: {
      memory_type: memType,
      importance_score: imp,
      persistence_score: pers,
      usefulness_score: use,
      final_score: finalScore,
      decision: decision,
      stored: decision === 'LONG_TERM',
      candidate_results: [{
        candidate_text: text,
        memory_type: memType,
        category: isPersonal ? 'personal_identity' : 'general',
        decision: decision,
        stored: decision === 'LONG_TERM',
        final_score: finalScore
      }]
    },
    memories_used: state.allMemories.slice(0, 2)
  };

  const categoryName = isPersonal ? 'personal_identity' : (isTemp ? 'chit_chat' : 'general');
  const responseText = decision === 'LONG_TERM'
    ? `Stored "${text}" into Persistent Long-Term Memory as ${memType} memory (Category: ${categoryName}).`
    : `Noted "${text}" as ${memType} Memory (Category: ${categoryName}) in temporary session context.`;

  appendChatMessage('assistant', responseText, false, meta);

  state.processingLogs.unshift({
    timestamp: new Date().toISOString(),
    input: text,
    memory_type: memType,
    importance_score: imp,
    persistence_score: pers,
    usefulness_score: use,
    final_score: finalScore,
    decision: decision,
    stored: decision === 'LONG_TERM'
  });
  renderTelemetryLogs();
  renderVault();
}

function quickSend(promptText) {
  const input = document.getElementById('chatInput');
  input.value = promptText;
  handleChatSubmit();
}

function escapeHtml(str) {
  if (!str) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function appendChatMessage(role, content, isTyping = false, meta = null) {
  const thread = document.getElementById('chatThread');
  if (!thread) return null;
  const msgId = `msg_${Date.now()}_${Math.random().toString(36).substr(2, 4)}`;

  const isAtBottom = thread.scrollHeight - thread.clientHeight <= thread.scrollTop + 80;

  const div = document.createElement('div');
  div.className = `chat-msg ${role}`;
  div.id = msgId;

  // Compact orb stage when conversation starts
  const stage = document.getElementById('particleWaveStage');
  if (stage) stage.classList.add('has-chat');

  const bubble = document.createElement('div');
  bubble.className = 'chat-bubble';

  if (isTyping) {
    bubble.innerHTML = `<span style="font-style:italic; color:#8B5CF6;">${content}</span>`;
  } else if (role === 'assistant') {
    bubble.innerHTML = formatMarkdown(content);

    // Render memory classification card if metadata exists
    if (meta && (meta.memory_processing || (meta.memories_used && meta.memories_used.length > 0))) {
      const proc = meta.memory_processing || {};
      const memType = (proc.memory_type || 'SEMANTIC').toUpperCase();
      const decision = (proc.decision || (proc.stored ? 'LONG_TERM' : 'TEMPORARY')).toUpperCase();
      const isStored = proc.stored !== false && decision === 'LONG_TERM';
      const finalScore = proc.final_score != null ? Number(proc.final_score).toFixed(2) : null;
      const candidates = proc.candidate_results || proc.memories || proc.extracted_memories || [];

      const card = document.createElement('div');
      card.className = 'chat-memory-card';

      let typeIcon = '🧠';
      let typeClass = 'type-semantic';
      if (memType === 'EPISODIC') { typeIcon = '🎬'; typeClass = 'type-episodic'; }
      else if (memType === 'PROCEDURAL') { typeIcon = '⚙️'; typeClass = 'type-procedural'; }
      else if (memType === 'TEMPORARY' || memType === 'OTHER') { typeIcon = '⏳'; typeClass = 'type-temporary'; }

      const decisionIcon = isStored ? '💾' : '⏱️';
      const decisionLabel = isStored ? 'Stored in Long-Term Memory' : 'Session Context';
      const decisionClass = isStored ? 'decision-longterm' : 'decision-temp';

      let chipsHtml = '';
      if (candidates && candidates.length > 0) {
        chipsHtml = `
          <div class="chat-mem-extracted">
            <div class="chat-mem-extracted-title">
              <span>🏷️ Classified Atomic Memories (${candidates.length})</span>
            </div>
            <div class="chat-mem-chips">
              ${candidates.map(c => {
                const text = c.candidate_text || c.memory_text || c.content || '';
                const cType = (c.memory_type || memType).toUpperCase();
                const cCat = c.category || c.sub_type || 'fact';
                const cStored = c.stored !== false && (c.decision === 'LONG_TERM' || isStored);
                let cIcon = '🧠';
                if (cType === 'EPISODIC') cIcon = '🎬';
                else if (cType === 'PROCEDURAL') cIcon = '⚙️';
                else if (cType === 'TEMPORARY') cIcon = '⏳';
                return `
                  <div class="chat-mem-chip ${cStored ? 'chip-stored' : 'chip-temp'}">
                    <span class="chip-type-tag">${cIcon} ${escapeHtml(cType)}</span>
                    <span class="chip-text">${escapeHtml(text)}</span>
                    <span class="chip-cat">${escapeHtml(cCat)}</span>
                  </div>
                `;
              }).join('')}
            </div>
          </div>
        `;
      }

      let recalledHtml = '';
      if (meta.memories_used && meta.memories_used.length > 0) {
        recalledHtml = `
          <div class="chat-mem-recalled">
            <span class="recalled-badge">⚡ Context Grounded</span>
            <span>Recalled <strong>${meta.memories_used.length}</strong> previous memories from vault</span>
          </div>
        `;
      }

      card.innerHTML = `
        <div class="chat-mem-header">
          <div class="chat-mem-meta-left">
            <span class="chat-mem-tag ${typeClass}">
              <span class="tag-icon">${typeIcon}</span>
              <span class="tag-title">${memType} MEMORY</span>
            </span>
            <span class="chat-mem-tag ${decisionClass}">
              <span class="tag-icon">${decisionIcon}</span>
              <span class="tag-title">${decisionLabel}</span>
            </span>
          </div>
          ${finalScore ? `
            <div class="chat-mem-score">
              <span class="score-label">Retention Score:</span>
              <span class="score-val">${finalScore}</span>
            </div>
          ` : ''}
        </div>
        ${chipsHtml}
        ${recalledHtml}
      `;

      bubble.appendChild(card);
    }
  } else {
    const p = document.createElement('p');
    p.textContent = content;
    bubble.appendChild(p);
  }

  div.appendChild(bubble);
  thread.appendChild(div);

  // Smart auto-scroll only if user is at bottom or user sent message
  if (isAtBottom || role === 'user') {
    thread.scrollTop = thread.scrollHeight;
  }

  return msgId;
}

function removeChatMessage(id) {
  const el = document.getElementById(id);
  if (el) el.remove();
}

// ==========================================================================
// Dynamic Bubbles & Ropes Simulation
// ==========================================================================
let canvas, ctx;
let canvasWidth = 800, canvasHeight = 600;
let dragNode = null;
let dragOffsetX = 0, dragOffsetY = 0;
let selectedBubble = null;
let isPanning = false;
let panStartX = 0, panStartY = 0;

const BUBBLE_THEMES = {
  semantic:   { top: '#bae6fd', mid: '#38bdf8', bot: '#0369a1', glow: '#38bdf8', emoji: '🧠' },
  episodic:   { top: '#fbcfe8', mid: '#ec4899', bot: '#9d174d', glow: '#ec4899', emoji: '🎬' },
  procedural: { top: '#fef3c7', mid: '#fbbf24', bot: '#b45309', glow: '#fbbf24', emoji: '⚙️' },
  temporary:  { top: '#e9d5ff', mid: '#a855f7', bot: '#6b21a8', glow: '#a855f7', emoji: '⏳' }
};

function initGraphSimulation() {
  canvas = document.getElementById('bubbleRopeCanvas');
  if (!canvas) return;
  ctx = canvas.getContext('2d');

  resizeCanvas();
  window.addEventListener('resize', resizeCanvas);

  // Mouse / Touch Dragging and Panning
  canvas.addEventListener('mousedown', (e) => {
    const rect = canvas.getBoundingClientRect();
    const rawMx = e.clientX - rect.left;
    const rawMy = e.clientY - rect.top;

    // Transform by zoom and pan
    const mx = (rawMx - state.graphPanX) / state.graphZoom;
    const my = (rawMy - state.graphPanY) / state.graphZoom;

    dragNode = state.graphNodes.find(n => Math.hypot(n.x - mx, n.y - my) <= n.radius + 6);
    if (dragNode) {
      dragNode.isDragging = true;
      dragOffsetX = mx - dragNode.x;
      dragOffsetY = my - dragNode.y;
      selectedBubble = dragNode;
      showInspector(dragNode);
    } else {
      // Pan canvas
      isPanning = true;
      panStartX = rawMx - state.graphPanX;
      panStartY = rawMy - state.graphPanY;
    }
  });

  window.addEventListener('mousemove', (e) => {
    const rect = canvas.getBoundingClientRect();
    const rawMx = e.clientX - rect.left;
    const rawMy = e.clientY - rect.top;

    if (dragNode) {
      const mx = (rawMx - state.graphPanX) / state.graphZoom;
      const my = (rawMy - state.graphPanY) / state.graphZoom;
      dragNode.x = mx - dragOffsetX;
      dragNode.y = my - dragOffsetY;
      dragNode.vx = 0;
      dragNode.vy = 0;
    } else if (isPanning) {
      state.graphPanX = rawMx - panStartX;
      state.graphPanY = rawMy - panStartY;
    }
  });

  window.addEventListener('mouseup', () => {
    if (dragNode) {
      dragNode.isDragging = false;
      dragNode = null;
    }
    isPanning = false;
  });

  // Wheel zoom
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.08 : 0.92;
    zoomGraph(factor);
  });

  requestAnimationFrame(graphAnimationLoop);
}

function zoomGraph(factor) {
  state.graphZoom = Math.max(0.4, Math.min(2.5, state.graphZoom * factor));
}

function resizeCanvas() {
  if (!canvas) return;
  const parent = canvas.parentElement;
  if (!parent) return;
  const w = parent.clientWidth || window.innerWidth;
  const h = parent.clientHeight || window.innerHeight;
  if (w > 0 && h > 0) {
    canvasWidth = canvas.width = w;
    canvasHeight = canvas.height = h;
  }
}

async function loadGraph() {
  try {
    const res = await fetch(`${API_BASE}/memory/graph?limit=100`);
    if (res.ok) {
      const data = await res.json();
      buildBubbleNetwork(data.nodes || [], data.edges || []);
      return;
    }
  } catch (err) {}

  // Sample bubble memories with natural rope connections
  const sampleNodes = [
    { id: '1', label: 'Python & FastAPI Backend', type: 'semantic' },
    { id: '2', label: 'Agentic Memory Engine', type: 'procedural' },
    { id: '3', label: 'Chat Session Context', type: 'episodic' },
    { id: '4', label: 'Temporary Observation', type: 'temporary' },
    { id: '5', label: 'MongoDB Persistent Vault', type: 'semantic' },
    { id: '6', label: 'Autonomous Decision Threshold', type: 'procedural' }
  ];
  const sampleEdges = [
    { source: '1', target: '2', relationship: 'powers' },
    { source: '2', target: '3', relationship: 'retains' },
    { source: '4', target: '2', relationship: 'filtered_by' },
    { source: '5', target: '1', relationship: 'persists' },
    { source: '6', target: '2', relationship: 'governs' }
  ];
  buildBubbleNetwork(sampleNodes, sampleEdges);
}

function buildBubbleNetwork(rawNodes, rawEdges) {
  const cx = canvasWidth / 2 || 400;
  const cy = canvasHeight / 2 || 300;

  state.graphNodes = rawNodes.map((n, i) => {
    const angle = (i / Math.max(1, rawNodes.length)) * Math.PI * 2;
    const dist = 120 + (i % 3) * 55;
    const typeKey = (n.type || 'semantic').toLowerCase();
    const theme = BUBBLE_THEMES[typeKey] || BUBBLE_THEMES.semantic;

    return {
      id: String(n.id || i),
      label: n.label || n.content || `Memory ${i + 1}`,
      type: typeKey,
      theme: theme,
      x: cx + Math.cos(angle) * dist + (Math.random() - 0.5) * 40,
      y: cy + Math.sin(angle) * dist + (Math.random() - 0.5) * 40,
      vx: (Math.random() - 0.5) * 0.8,
      vy: (Math.random() - 0.5) * 0.8,
      radius: 38 + (i % 3) * 4,
      phase: Math.random() * Math.PI * 2,
      isDragging: false,
      raw: n
    };
  });

  state.graphEdges = rawEdges.map(e => ({
    source: String(e.source),
    target: String(e.target),
    relationship: e.relationship || 'rope_tie',
    restLength: 135
  }));

  if (state.graphEdges.length === 0 && state.graphNodes.length > 1) {
    for (let i = 0; i < state.graphNodes.length - 1; i++) {
      state.graphEdges.push({
        source: state.graphNodes[i].id,
        target: state.graphNodes[i + 1].id,
        relationship: 'linked_tie',
        restLength: 130
      });
    }
  }
}

// Physics Loop for Bubbles & Ropes
let animTime = 0;
function graphAnimationLoop() {
  animTime += 0.02;
  if (ctx && canvasWidth && canvasHeight) {
    ctx.clearRect(0, 0, canvasWidth, canvasHeight);

    ctx.save();
    ctx.translate(state.graphPanX, state.graphPanY);
    ctx.scale(state.graphZoom, state.graphZoom);

    // Connected set for highlighting
    const connectedIds = new Set();
    if (selectedBubble) {
      connectedIds.add(selectedBubble.id);
      for (const e of state.graphEdges) {
        if (e.source === selectedBubble.id) connectedIds.add(e.target);
        if (e.target === selectedBubble.id) connectedIds.add(e.source);
      }
    }

    // 1. Spring physics for ropes
    for (const edge of state.graphEdges) {
      const s = state.graphNodes.find(n => n.id === edge.source);
      const t = state.graphNodes.find(n => n.id === edge.target);
      if (!s || !t) continue;

      const dx = t.x - s.x;
      const dy = t.y - s.y;
      const dist = Math.hypot(dx, dy) || 1;
      const diff = dist - edge.restLength;
      const force = diff * 0.022;

      const fx = (dx / dist) * force;
      const fy = (dy / dist) * force;

      if (!s.isDragging) { s.vx += fx; s.vy += fy; }
      if (!t.isDragging) { t.vx -= fx; t.vy -= fy; }
    }

    // 2. Bubble collisions
    for (let i = 0; i < state.graphNodes.length; i++) {
      for (let j = i + 1; j < state.graphNodes.length; j++) {
        const a = state.graphNodes[i];
        const b = state.graphNodes[j];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dist = Math.hypot(dx, dy) || 1;
        const minDist = a.radius + b.radius + 12;

        if (dist < minDist) {
          const overlap = (minDist - dist) * 0.5;
          const nx = dx / dist;
          const ny = dy / dist;

          if (!a.isDragging) { a.x -= nx * overlap; a.y -= ny * overlap; a.vx -= nx * 0.5; a.vy -= ny * 0.5; }
          if (!b.isDragging) { b.x += nx * overlap; b.y += ny * overlap; b.vx += nx * 0.5; b.vy += ny * 0.5; }
        }
      }
    }

    // 3. Movement & Floating Drift
    for (const node of state.graphNodes) {
      if (!node.isDragging) {
        if (state.floatActive) {
          node.vy += Math.sin(animTime + node.phase) * 0.12;
          node.vx += Math.cos(animTime + node.phase) * 0.08;
        }

        node.x += node.vx;
        node.y += node.vy;
        node.vx *= 0.92;
        node.vy *= 0.92;

        // Virtual boundary containment
        const pad = node.radius + 12;
        if (node.x < pad) { node.x = pad; node.vx *= -0.7; }
        if (node.x > 1400 - pad) { node.x = 1400 - pad; node.vx *= -0.7; }
        if (node.y < pad) { node.y = pad; node.vy *= -0.7; }
        if (node.y > 1000 - pad) { node.y = 1000 - pad; node.vy *= -0.7; }
      }
    }

    // 4. Draw Braided Ropes & Knots
    for (const edge of state.graphEdges) {
      const s = state.graphNodes.find(n => n.id === edge.source);
      const t = state.graphNodes.find(n => n.id === edge.target);
      if (!s || !t) continue;

      const isConnectedToSelected = selectedBubble && (edge.source === selectedBubble.id || edge.target === selectedBubble.id);
      const isDimmed = selectedBubble && !isConnectedToSelected;

      ctx.save();
      if (isDimmed) ctx.globalAlpha = 0.2;

      const dist = Math.hypot(t.x - s.x, t.y - s.y);
      const midX = (s.x + t.x) / 2;
      const midY = (s.y + t.y) / 2;
      const sag = Math.max(0, 20 - (dist / edge.restLength) * 15);
      const ctrlX = midX;
      const ctrlY = midY + sag;

      // Rope shadow
      ctx.beginPath();
      ctx.moveTo(s.x, s.y);
      ctx.quadraticCurveTo(ctrlX, ctrlY, t.x, t.y);
      ctx.strokeStyle = 'rgba(0, 0, 0, 0.45)';
      ctx.lineWidth = isConnectedToSelected ? 7 : 5;
      ctx.stroke();

      // Main rope cord
      ctx.beginPath();
      ctx.moveTo(s.x, s.y);
      ctx.quadraticCurveTo(ctrlX, ctrlY, t.x, t.y);
      ctx.strokeStyle = isConnectedToSelected ? '#f59e0b' : '#d4a373';
      ctx.lineWidth = isConnectedToSelected ? 4.5 : 3.5;
      ctx.stroke();

      // Braided highlight
      ctx.beginPath();
      ctx.setLineDash([4, 4]);
      ctx.moveTo(s.x, s.y);
      ctx.quadraticCurveTo(ctrlX, ctrlY, t.x, t.y);
      ctx.strokeStyle = '#fae1c7';
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.setLineDash([]);

      // Knots on bubble perimeter
      drawKnot(s, ctrlX, ctrlY);
      drawKnot(t, ctrlX, ctrlY);

      // Label
      if (edge.relationship && edge.relationship !== 'rope_tie') {
        ctx.font = '10.5px sans-serif';
        const w = ctx.measureText(edge.relationship).width;
        ctx.fillStyle = 'rgba(20, 10, 42, 0.9)';
        ctx.fillRect(ctrlX - w / 2 - 5, ctrlY - 8, w + 10, 16);
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.15)';
        ctx.strokeRect(ctrlX - w / 2 - 5, ctrlY - 8, w + 10, 16);
        ctx.fillStyle = '#e2e8f0';
        ctx.textAlign = 'center';
        ctx.fillText(edge.relationship, ctrlX, ctrlY + 4);
      }
      ctx.restore();
    }

    // 5. Draw Glossy 3D Bubbles
    for (const node of state.graphNodes) {
      const isSel = selectedBubble && selectedBubble.id === node.id;
      const isConnected = connectedIds.has(node.id);
      const isDimmed = selectedBubble && !isConnected;
      const r = node.radius;

      ctx.save();
      if (isDimmed) ctx.globalAlpha = 0.3;

      // Aura glow
      ctx.beginPath();
      ctx.arc(node.x, node.y, r + (isSel ? 15 : 7), 0, Math.PI * 2);
      ctx.fillStyle = isSel ? 'rgba(255, 255, 255, 0.45)' : `${node.theme.glow}28`;
      ctx.fill();

      // 3D Spherical Gradient
      const grad = ctx.createRadialGradient(
        node.x - r * 0.35, node.y - r * 0.35, r * 0.1,
        node.x, node.y, r
      );
      grad.addColorStop(0, '#ffffff');
      grad.addColorStop(0.25, node.theme.top);
      grad.addColorStop(0.65, node.theme.mid);
      grad.addColorStop(1, node.theme.bot);

      ctx.beginPath();
      ctx.arc(node.x, node.y, r, 0, Math.PI * 2);
      ctx.fillStyle = grad;
      ctx.fill();

      ctx.strokeStyle = isSel ? '#ffffff' : 'rgba(255, 255, 255, 0.7)';
      ctx.lineWidth = isSel ? 3.5 : 1.8;
      ctx.stroke();

      // Gloss specular reflection
      ctx.beginPath();
      ctx.ellipse(node.x - r * 0.35, node.y - r * 0.38, r * 0.28, r * 0.14, -Math.PI / 4, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(255, 255, 255, 0.75)';
      ctx.fill();

      // Emoji
      ctx.font = '16px sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(node.theme.emoji, node.x, node.y - 4);

      // Label text
      ctx.font = 'bold 11px sans-serif';
      ctx.fillStyle = '#ffffff';
      ctx.shadowColor = 'rgba(0, 0, 0, 0.8)';
      ctx.shadowBlur = 4;
      const short = node.label.length > 13 ? node.label.slice(0, 11) + '..' : node.label;
      ctx.fillText(short, node.x, node.y + 13);
      ctx.shadowBlur = 0;

      ctx.restore();
    }

    ctx.restore();
  }

  requestAnimationFrame(graphAnimationLoop);
}

function drawKnot(node, targetX, targetY) {
  const angle = Math.atan2(targetY - node.y, targetX - node.x);
  const kx = node.x + Math.cos(angle) * node.radius;
  const ky = node.y + Math.sin(angle) * node.radius;

  ctx.beginPath();
  ctx.arc(kx, ky, 5, 0, Math.PI * 2);
  ctx.fillStyle = '#b45309';
  ctx.fill();
  ctx.strokeStyle = '#fde68a';
  ctx.lineWidth = 1.5;
  ctx.stroke();
}

function shakeBubbles() {
  state.graphNodes.forEach(n => {
    n.vx += (Math.random() - 0.5) * 16;
    n.vy += (Math.random() - 0.5) * 16;
  });
}

function tugRopes() {
  state.graphEdges.forEach(e => {
    const s = state.graphNodes.find(n => n.id === e.source);
    const t = state.graphNodes.find(n => n.id === e.target);
    if (s && t) {
      const dx = t.x - s.x;
      const dy = t.y - s.y;
      s.vx += dx * 0.08;
      s.vy += dy * 0.08;
      t.vx -= dx * 0.08;
      t.vy -= dy * 0.08;
    }
  });
}

function toggleFloat() {
  state.floatActive = !state.floatActive;
}

function resetGraphView() {
  state.graphZoom = 1;
  state.graphPanX = 0;
  state.graphPanY = 0;
  const cx = canvasWidth / 2 || 400;
  const cy = canvasHeight / 2 || 300;
  state.graphNodes.forEach((n, i) => {
    const angle = (i / Math.max(1, state.graphNodes.length)) * Math.PI * 2;
    n.x = cx + Math.cos(angle) * 130;
    n.y = cy + Math.sin(angle) * 130;
    n.vx = 0; n.vy = 0;
  });
}

function showInspector(node) {
  const card = document.getElementById('bubbleDetailSheet') || document.getElementById('bubbleInspector');
  if (!card) return;
  const typeEl = document.getElementById('detailType') || document.getElementById('inspectorType');
  const textEl = document.getElementById('detailContent') || document.getElementById('inspectorText');
  const metaEl = document.getElementById('detailMeta') || document.getElementById('inspectorMeta');

  if (typeEl) typeEl.textContent = `${node.theme.emoji} ${node.type.toUpperCase()} BUBBLE`;
  if (textEl) textEl.textContent = node.label;
  const connected = state.graphEdges.filter(e => e.source === node.id || e.target === node.id).length;
  if (metaEl) metaEl.textContent = `Node ID: ${node.id} | Tied Ropes: ${connected} | Radius: ${node.radius}px | Type: ${node.type.toUpperCase()}`;
  card.style.display = 'block';
}

function closeInspector() {
  const card = document.getElementById('bubbleDetailSheet') || document.getElementById('bubbleInspector');
  if (card) card.style.display = 'none';
  selectedBubble = null;
}

const closeBubbleDetail = closeInspector;
const floatDrift = toggleFloat;
const resetView = resetGraphView;

// ==========================================================================
// Memory Vault Subpage
// ==========================================================================
async function loadMemories() {
  const grid = document.getElementById('vaultGrid');
  if (grid) grid.innerHTML = '<div class="loading-state">Loading memories...</div>';

  try {
    const [resMain, resTemp] = await Promise.all([
      fetch(`${API_BASE}/memories?limit=150`),
      fetch(`${API_BASE}/memories?type=temporary&limit=50`).catch(() => null)
    ]);
    if (resMain.ok) {
      const data = await resMain.json();
      const merged = [...(data.items || [])];
      const seenIds = new Set(merged.map(m => m.id));
      if (resTemp && resTemp.ok) {
        const tempData = await resTemp.json();
        for (const item of (tempData.items || [])) {
          if (!seenIds.has(item.id)) {
            seenIds.add(item.id);
            merged.push(item);
          }
        }
      }
      state.allMemories = merged;
      renderVault();
      return;
    }
  } catch (err) {}

  if (state.allMemories.length === 0) {
    state.allMemories = [
      { id: '1', content: 'User prefers Python, FastAPI, and MongoDB backend architecture.', memory_type: 'semantic', importance: 0.92, relevance: 0.90, created_at: new Date().toISOString() },
      { id: '2', content: 'Design aesthetic strictly follows dark cosmic glow with bubble and rope graph.', memory_type: 'semantic', importance: 0.95, relevance: 0.94, created_at: new Date().toISOString() },
      { id: '3', content: 'Pre-deployment verification checks executed with 173 automated tests passing.', memory_type: 'episodic', importance: 0.85, relevance: 0.82, created_at: new Date().toISOString() }
    ];
  }
  renderVault();
}

function renderVault() {
  updateRightPanel();
  const grid = document.getElementById('vaultGrid');
  if (!grid) return;
  const filter = state.vaultFilter.toLowerCase();
  const search = state.vaultSearch.toLowerCase();

  const list = state.allMemories.filter(m => {
    const matchType = filter === 'all' || (m.memory_type || '').toLowerCase() === filter;
    const matchSearch = !search || (m.content || '').toLowerCase().includes(search);
    return matchType && matchSearch;
  });

  if (list.length === 0) {
    grid.innerHTML = '<div style="grid-column: 1/-1; text-align:center; padding:30px; color:#94a3b8;">No memories match the filter criteria.</div>';
    return;
  }

  grid.innerHTML = list.map(m => `
    <div class="mem-card">
      <div style="display:flex; justify-content:space-between; margin-bottom:8px;">
        <span class="mem-tag ${escapeHtml((m.memory_type || 'semantic').toLowerCase())}">${escapeHtml(m.memory_type || 'MEMORY')}</span>
        <span style="font-size:11px; color:#94a3b8;">${m.created_at ? new Date(m.created_at).toLocaleDateString() : 'Active'}</span>
      </div>
      <p style="font-size:13.5px; line-height:1.5; color:#ffffff; margin-bottom:12px; flex:1;">${escapeHtml(m.content || '')}</p>
      <div style="display:flex; justify-content:space-between; align-items:center; border-top:1px solid rgba(255,255,255,0.08); padding-top:8px; font-size:11.5px; color:#94a3b8;">
        <span>Score: <strong style="color:#ec4899;">${m.relevance ?? m.final_score ?? '0.85'}</strong></span>
        <button style="background:none; border:none; color:#f87171; cursor:pointer;" onclick="deleteMemory('${escapeHtml(m.id)}')">Delete</button>
      </div>
    </div>
  `).join('');
}

function filterVault(type) {
  state.vaultFilter = type;
  document.querySelectorAll('.pill-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.filter === type);
  });
  renderVault();
}

function searchVault() {
  state.vaultSearch = document.getElementById('vaultSearch').value.trim();
  renderVault();
}

async function deleteMemory(id) {
  if (!confirm('Are you sure you want to delete this memory?')) return;
  try {
    await fetch(`${API_BASE}/memories/${id}`, { method: 'DELETE' });
  } catch (e) {}
  state.allMemories = state.allMemories.filter(m => m.id !== id);
  renderVault();
  loadGraph();
  loadTelemetry();
}

function openAddMemoryModal() {
  const modal = document.getElementById('addMemoryModal');
  if (modal) modal.classList.add('open');
}

async function handleAddMemory(e) {
  e.preventDefault();
  const content = document.getElementById('newMemContent').value.trim();
  if (!content) return;
  const type = document.getElementById('newMemType').value;
  const category = document.getElementById('newMemCategory').value.trim() || 'general';
  const imp = parseFloat(document.getElementById('newMemImp')?.value ?? '0.85') || 0.85;
  const pers = parseFloat(document.getElementById('newMemPers')?.value ?? '0.85') || 0.85;
  const use = parseFloat(document.getElementById('newMemUse')?.value ?? '0.80') || 0.80;

  const newMem = {
    content,
    memory_type: type,
    category,
    importance_score: imp,
    persistence_score: pers,
    usefulness_score: use,
    reason: 'Manual entry',
    is_temporary: type.toUpperCase() === 'TEMPORARY'
  };

  try {
    const res = await fetch(`${API_BASE}/memories`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(newMem)
    });
    if (res.ok) {
      document.getElementById('newMemContent').value = '';
      closeModal('addMemoryModal');
      await loadMemories();
      loadGraph();
      return;
    }
  } catch (err) {}

  state.allMemories.unshift({
    id: `mem_${Date.now()}`,
    content,
    memory_type: type.toLowerCase(),
    importance: imp,
    relevance: Number((imp * 0.35 + pers * 0.35 + use * 0.30).toFixed(2)),
    created_at: new Date().toISOString()
  });
  document.getElementById('newMemContent').value = '';
  closeModal('addMemoryModal');
  renderVault();
}

// ==========================================================================
// Collections Subpage
// ==========================================================================
function switchCollectionTab(tab) {
  state.currentCollection = tab;
  document.getElementById('tabColProjects')?.classList.toggle('active', tab === 'projects');
  document.getElementById('tabColDocs')?.classList.toggle('active', tab === 'documents');
  loadCollections(tab);
}

async function loadCollections(type) {
  const grid = document.getElementById('collectionsGrid');
  if (!grid) return;
  grid.innerHTML = '<div class="loading-state">Loading items...</div>';

  try {
    const res = await fetch(`${API_BASE}/${type}`);
    if (res.ok) {
      const data = await res.json();
      renderCollections(data.items || []);
      return;
    }
  } catch (err) {}

  const fallback = type === 'projects' ? [
    { title: 'Project MASH Agentic System', content: 'Modern agentic architecture with grounded memory recall and interactive bubble graph physics.', category: 'AI Architecture' },
    { title: 'Dynamic Bubbles & Ropes Visualizer', content: 'Physics-based catenary rope spring simulation representing memory relationships.', category: 'Interactive UI' }
  ] : [
    { title: 'FastAPI REST Architecture Spec', content: 'Provides endpoints for /health, /chat, /memories, /memory/graph, and /analytics.', category: 'Documentation' },
    { title: 'Verification & Pytest Suite', content: '184 automated tests covering schema validation and grounded chat generation.', category: 'Testing' }
  ];
  renderCollections(fallback);
}

function renderCollections(items) {
  const grid = document.getElementById('collectionsGrid');
  if (!grid) return;
  if (items.length === 0) {
    grid.innerHTML = '<div style="grid-column:1/-1; text-align:center; padding:24px; color:#94a3b8;">No records in this collection.</div>';
    return;
  }

  grid.innerHTML = items.map(it => `
    <div class="col-card-box">
      <h4 style="color:#ffffff; font-size:15px; margin-bottom:6px;">${escapeHtml(it.title || it.name || 'Untitled')}</h4>
      <p style="font-size:13px; color:#c9c3dd; line-height:1.45; margin-bottom:10px;">${escapeHtml(it.content || it.description || 'No description.')}</p>
      <span style="font-size:11px; color:#94a3b8; font-family:var(--font-mono);">Category: ${escapeHtml(it.category || 'general')}</span>
    </div>
  `).join('');

  const countProj = document.getElementById('countProjects');
  const countDocs = document.getElementById('countDocs');
  if (state.currentCollection === 'projects' && countProj) {
    countProj.textContent = items.length;
  } else if (countDocs) {
    countDocs.textContent = items.length;
  }
}

function openAddDocModal(type) {
  document.getElementById('docTypeVal').value = type;
  document.getElementById('docModalTitle').textContent = type === 'project' ? 'Add New Project' : 'Add New Document';
  document.getElementById('addDocModal').classList.add('open');
}

async function handleAddDoc(e) {
  e.preventDefault();
  const type = document.getElementById('docTypeVal').value;
  const colName = type === 'project' ? 'projects' : 'documents';
  const title = document.getElementById('newDocTitle').value.trim();
  const category = document.getElementById('newDocCat').value.trim() || 'general';
  const content = document.getElementById('newDocContent').value.trim();

  try {
    await fetch(`${API_BASE}/${colName}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title, category, content })
    });
  } catch (err) {}

  closeModal('addDocModal');
  loadCollections(colName);
}

// ==========================================================================
// Telemetry & Logs
// ==========================================================================
async function loadTelemetry() {
  const totalEl = document.getElementById('teleTotal');
  const impEl = document.getElementById('teleImp');
  const relEl = document.getElementById('teleRel');
  const useEl = document.getElementById('teleUse');

  const avg = (arr) => arr.length ? (arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(2) : '0.00';
  const memImps = state.allMemories.map(m => Number(m.importance)).filter(n => !Number.isNaN(n));
  const memRels = state.allMemories.map(m => Number(m.relevance ?? m.final_score)).filter(n => !Number.isNaN(n));
  const memUses = state.allMemories.map(m => Number(m.confidence)).filter(n => !Number.isNaN(n));

  try {
    const [analyticsRes, logsRes] = await Promise.all([
      fetch(`${API_BASE}/analytics`),
      fetch(`${API_BASE}/processing/logs?limit=50`)
    ]);

    if (logsRes.ok) {
      const logsData = await logsRes.json();
      if (Array.isArray(logsData.items) && logsData.items.length > 0) {
        state.processingLogs = logsData.items.map(l => ({
          timestamp: l.timestamp || l.created_at || new Date().toISOString(),
          input: l.input || '',
          memory_type: l.memory_type || 'N/A',
          importance_score: l.importance_score ?? null,
          persistence_score: l.persistence_score ?? null,
          usefulness_score: l.usefulness_score ?? null,
          final_score: l.final_score ?? null,
          decision: l.decision || 'N/A',
          stored: Boolean(l.stored)
        }));
      }
    }

    if (analyticsRes.ok) {
      const data = await analyticsRes.json();
      if (totalEl) totalEl.textContent = data.total_memories ?? state.allMemories.length;
      if (impEl) impEl.textContent = data.avg_importance != null ? Number(data.avg_importance).toFixed(2) : avg(memImps);
      if (relEl) relEl.textContent = data.avg_final_score != null ? Number(data.avg_final_score).toFixed(2) : avg(memRels);
      if (useEl) useEl.textContent = data.avg_usefulness != null ? Number(data.avg_usefulness).toFixed(2) : avg(memUses);
      renderTelemetryLogs();
      return;
    }
  } catch (err) {}

  if (totalEl) totalEl.textContent = state.allMemories.length;
  if (impEl) impEl.textContent = avg(memImps);
  if (relEl) relEl.textContent = avg(memRels);
  if (useEl) useEl.textContent = avg(memUses);
  renderTelemetryLogs();
}

function renderTelemetryLogs() {
  const tbody = document.getElementById('teleTableBody');
  if (!tbody) return;
  if (state.processingLogs.length === 0) {
    tbody.innerHTML = '<tr><td colspan="7" style="text-align:center; padding:20px; color:#94a3b8;">No processing logs yet. Send a message in Chat!</td></tr>';
    return;
  }

  tbody.innerHTML = state.processingLogs.map(l => `
    <tr>
      <td style="font-family:var(--font-mono); font-size:11px;">${new Date(l.timestamp).toLocaleTimeString()}</td>
      <td style="max-width:200px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">${escapeHtml(l.input)}</td>
      <td><span class="mem-tag ${escapeHtml((l.memory_type || 'other').toLowerCase())}">${escapeHtml(l.memory_type)}</span></td>
      <td style="font-family:var(--font-mono);">${l.importance_score ?? '-'}/${l.persistence_score ?? '-'}/${l.usefulness_score ?? '-'}</td>
      <td style="font-family:var(--font-mono); font-weight:700; color:#ec4899;">${l.final_score ?? '-'}</td>
      <td><strong style="color:${l.decision === 'LONG_TERM' ? '#34d399' : '#f87171'}">${escapeHtml(l.decision)}</strong></td>
      <td>${l.stored ? '✔ Stored' : 'Transient'}</td>
    </tr>
  `).join('');
}
