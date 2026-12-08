/**
 * MASH • Agentic Memory Assistant
 * Modern AI Chatbot & Interactive Bubbles and Ropes Memory Simulation
 */

const API_BASE = ['8501', '5173', '3000'].includes(window.location.port) || window.location.protocol === 'file:'
  ? 'http://127.0.0.1:8000'
  : '';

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
  graphTypeFilter: 'all',
  graphSearchQuery: '',
  graphClusterHeaders: [],
  graphMultiSelect: false,
  graphSelectedIds: new Set(),
  lastGreeting: '',
  floatActive: true,
  isRecordingVoice: false,
  voiceCancelled: false,
  profileName: '',
  userId: 'default_user',
  authToken: '',
  authUser: null,
  isAuthenticated: false,
  authMode: 'login',
  llmProvider: 'auto',
  modelsInfo: null,
  localPcOllama: { checked: false, available: false, models: [] },
  activeConversationId: null,
  conversations: [],
  pendingAttachments: []
};

// ==========================================================================
// Initialization
// ==========================================================================
document.addEventListener('DOMContentLoaded', async () => {
  // Restore sidebar state from localStorage
  const savedSidebar = localStorage.getItem('mash_sidebar_collapsed');
  if (savedSidebar === 'true') {
    state.sidebarCollapsed = true;
    const sidebar = document.getElementById('leftSidebar');
    if (sidebar) sidebar.classList.add('collapsed');
  }

  // Restore theme preference
  const isLightTheme = localStorage.getItem('mash_theme') === 'light';
  if (isLightTheme) {
    document.body.classList.add('high-contrast-studio');
  }
  document.documentElement.style.colorScheme = isLightTheme ? 'light' : 'dark';

  // Restore deployment-ready workspace profile & credential session
  restoreUserProfile();
  await initAuthSession();

  // Check reduced-motion preference
  if (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
    state.floatActive = false;
  }

  initChatInput();
  initHeaderActions();
  init3DOrb();
  initGraphSimulation();
  refreshStatus();
  setInterval(() => {
    if (!document.hidden) refreshStatus();
  }, 30000);
  loadMemories();
  loadConversations();
  startSideRailClock();
  loadAssistantBriefing();
  setTimeout(() => {
    loadGraph();
    loadTelemetry();
  }, 1200);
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

function toggleMobileSidebar() {
  if (window.innerWidth > 768) {
    toggleSidebar();
    return;
  }
  const sidebar = document.getElementById('leftSidebar');
  if (sidebar) {
    sidebar.classList.toggle('mobile-open');
  }
}

function toggleFullscreen() {
  const target = document.documentElement;
  if (!document.fullscreenElement) {
    if (target.requestFullscreen) {
      target.requestFullscreen().catch(() => {
        document.body.classList.toggle('zen-focus-mode');
        setTimeout(resizeCanvas, 200);
      });
    } else {
      document.body.classList.toggle('zen-focus-mode');
      setTimeout(resizeCanvas, 200);
    }
  } else {
    document.exitFullscreen().catch(() => {});
  }
}

// ==========================================================================
// Tab Switching
// ==========================================================================
const TAB_TITLES = {
  chat: { title: 'Chat', subtitle: 'Neural Memory • Grounded Recall' },
  graph: { title: 'Memory Graph', subtitle: 'Knowledge Architecture' },
  vault: { title: 'Memory Vault', subtitle: 'Persistent & Session Knowledge Records' },
  collections: { title: 'Projects & Docs', subtitle: 'Curated Knowledge Artifacts' },
  telemetry: { title: 'Analytics', subtitle: 'Evaluation & Audit Trail' }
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
  const counts = {
    semantic: state.allMemories.filter(m => (m.memory_type || '').toLowerCase() === 'semantic').length,
    episodic: state.allMemories.filter(m => (m.memory_type || '').toLowerCase() === 'episodic').length,
    procedural: state.allMemories.filter(m => (m.memory_type || '').toLowerCase() === 'procedural').length,
    temporary: state.allMemories.filter(m => ['temporary', 'other'].includes((m.memory_type || '').toLowerCase())).length
  };

  const semEl = document.getElementById('statSemanticCount');
  const epiEl = document.getElementById('statEpisodicCount');
  const proEl = document.getElementById('statProceduralCount');
  const tmpEl = document.getElementById('statTemporaryCount');
  if (semEl) semEl.textContent = counts.semantic;
  if (epiEl) epiEl.textContent = counts.episodic;
  if (proEl) proEl.textContent = counts.procedural;
  if (tmpEl) tmpEl.textContent = counts.temporary;

  const mixBar = document.getElementById('panelMixBar');
  if (mixBar) {
    const total = Math.max(1, counts.semantic + counts.episodic + counts.procedural + counts.temporary);
    mixBar.innerHTML = `
      <span class="seg-slice semantic" style="width:${(counts.semantic / total) * 100}%"></span>
      <span class="seg-slice episodic" style="width:${(counts.episodic / total) * 100}%"></span>
      <span class="seg-slice procedural" style="width:${(counts.procedural / total) * 100}%"></span>
      <span class="seg-slice temporary" style="width:${(counts.temporary / total) * 100}%"></span>
    `;
  }

  // Render recent memories list
  const listEl = document.getElementById('recentMemoriesList');
  if (!listEl) return;

  if (state.allMemories.length === 0) {
    listEl.innerHTML = '<div class="recent-empty-hint">No memories recorded yet. Start chatting to build long-term memory.</div>';
    return;
  }

  const recent = state.allMemories.slice(0, 5);
  listEl.innerHTML = recent.map(mem => {
    const type = (mem.memory_type || 'other').toLowerCase();
    const content = mem.content || mem.memory_text || mem.memory || '';
    const dateStr = mem.created_at ? new Date(mem.created_at).toLocaleDateString([], { month: 'short', day: 'numeric' }) : 'Recent';
    const cleanContent = escapeHtml(content);
    return `
      <div class="recent-memory-item" onclick="switchTab('vault')" title="View in Memory Vault">
        <div class="recent-memory-top">
          <span class="recent-memory-badge ${escapeHtml(type)}">${escapeHtml(type)}</span>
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

  const sidebar = document.getElementById('leftSidebar');
  if (sidebar) sidebar.classList.remove('mobile-open');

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
    resizeCanvas();
    loadGraph();
    setTimeout(resizeCanvas, 60);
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

let _pendingConversationPromise = null;

function clearChat(explicitNewChat = true) {
  state.chatMessages = [];
  state.activeConversationId = null;
  try {
    localStorage.removeItem('mash_active_conversation_id');
    if (explicitNewChat) {
      localStorage.setItem('mash_new_chat_mode', '1');
    } else {
      localStorage.removeItem('mash_new_chat_mode');
    }
  } catch (e) {}
  const thread = document.getElementById('chatThread');
  if (thread) thread.innerHTML = '';
  const studio = document.getElementById('chatStudioContainer');
  if (studio) studio.classList.add('is-empty');
  const stage = document.getElementById('particleWaveStage');
  if (stage) stage.classList.remove('has-chat');
  const welcome = document.getElementById('chatWelcomeCard');
  if (welcome) welcome.style.display = '';
  renderSidebarChats();
  loadAssistantBriefing();
  setOrbState('idle');
}

async function ensureActiveConversation() {
  if (state.activeConversationId) return state.activeConversationId;
  if (_pendingConversationPromise) return _pendingConversationPromise;

  _pendingConversationPromise = (async () => {
    try {
      const res = await fetch(`${API_BASE}/conversations`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          title: 'New Conversation',
          user_id: state.userId || 'default_user'
        })
      });
      if (res.ok) {
        const data = await res.json();
        const convId = data.conversation_id || data._id || data.id || null;
        if (convId) {
          state.activeConversationId = convId;
          return convId;
        }
      }
    } catch (err) {
    } finally {
      _pendingConversationPromise = null;
    }
    return null;
  })();

  return _pendingConversationPromise;
}

const TOPIC_TYPO_MAP = {
  phtosynthesis: 'photosynthesis',
  tommorw: 'tomorrow',
  tommorow: 'tomorrow',
  tomorow: 'tomorrow',
  cooding: 'coding',
  favoritecooding: 'favorite coding',
  explainme: 'explain',
  hav: 'have',
  wanna: 'want to',
  fav: 'favorite'
};

const TOPIC_STOPWORDS = new Set([
  'a', 'an', 'the', 'my', 'me', 'i', 'im', 'you', 'your', 'we', 'our', 'user', 'users',
  'is', 'am', 'are', 'was', 'were', 'be', 'been', 'to', 'for', 'of', 'in', 'on', 'at', 'by', 'from', 'with',
  'about', 'that', 'this', 'these', 'those', 'and', 'or', 'but', 'so', 'if', 'as', 'into', 'it', 'its',
  'do', 'does', 'did', 'can', 'could', 'would', 'should', 'will', 'shall', 'may', 'might',
  'please', 'yes', 'no', 'ok', 'okay', 'hey', 'hi', 'hello', 'yo',
  'tell', 'know', 'remember', 'note', 'ask', 'explain', 'describe', 'help', 'teach', 'show', 'give', 'list', 'all',
  'want', 'wants', 'need', 'needs', 'have', 'has', 'had', 'like', 'likes', 'love', 'loves',
  'prefer', 'prefers', 'favorite', 'favourite', 'name', 'call', 'called', 'live', 'lives', 'living',
  'study', 'studying', 'learn', 'learning', 'plan', 'planning', 'goal', 'goals', 'language', 'food',
  'today', 'tomorrow', 'tonight', 'yesterday', 'right', 'now', 'just', 'very', 'more', 'elaborate', 'answer'
]);

function extractShortTopicWords(rawText, fallback = 'Topic') {
  let clean = String(rawText || '').toLowerCase().replace(/'s\b/g, '');
  for (const [wrong, right] of Object.entries(TOPIC_TYPO_MAP)) {
    clean = clean.replace(new RegExp(`\\b${wrong}\\b`, 'gi'), right);
  }
  const tokens = (clean.match(/[a-z0-9]+/g) || []).filter(Boolean);
  let meaningful = tokens.filter(t => !TOPIC_STOPWORDS.has(t) && t.length > 1);
  if (meaningful.length === 0) {
    meaningful = tokens.filter(t => t.length > 1);
  }
  if (meaningful.length === 0) return fallback;

  const acronyms = new Set(['ai', 'ml', 'cs', 'db', 'api', 'ui', 'ux', 'sql', 'gate', 'pdf', 'id']);
  return meaningful.slice(0, 2).map(w => {
    if (acronyms.has(w)) return w.toUpperCase();
    if (w === 'numpy') return 'NumPy';
    if (w === 'fastapi') return 'FastAPI';
    if (w === 'mongodb') return 'MongoDB';
    return w.charAt(0).toUpperCase() + w.slice(1);
  }).join(' ');
}

function formatSidebarTitle(rawTitle) {
  const raw = String(rawTitle || '').trim();
  if (!raw || raw === 'Untitled Chat' || raw === 'New Conversation') return 'New Chat';
  const lower = raw.toLowerCase().replace(/[?!.,'"]+$/g, '').trim();
  if (['hi', 'hii', 'hello', 'hey', 'yo', 'ok', 'okay'].includes(lower)) {
    return 'Check-in';
  }
  if (/\bgate\b/.test(lower)) return 'GATE Exam';
  if (/\b(?:exam|test|quiz|midterm|final|viva)\b/.test(lower)) return 'Exam Prep';
  if (/\b(?:interview|screening)\b/.test(lower)) return 'Interview Prep';
  if (/\b(?:meeting|standup|sync|presentation)\b/.test(lower)) return 'Meeting Prep';
  if (/\b(?:do you know my|what do you remember|who am i|about me|personal memory recall|personal profile recall)\b/.test(lower)) {
    return 'Profile Recall';
  }
  if (/\b(?:personal profile|my name is)\b/.test(lower)) return 'User Profile';
  if (/\bpersonal preferences\b/.test(lower)) return 'Preferences';
  if (/\bschedule\b/.test(lower)) return 'Schedule';

  // Keep already-short custom 1-2 word titles intact
  const rawWords = raw.split(/\s+/).filter(Boolean);
  if (rawWords.length <= 2 && /^[A-Z]/.test(raw)) {
    return rawWords.join(' ');
  }
  return extractShortTopicWords(raw, 'Chat Topic');
}

function getTimeBucketLabel(isoStr) {
  if (!isoStr) return 'Recent';
  const dt = new Date(isoStr);
  if (Number.isNaN(dt.getTime())) return 'Recent';

  const now = new Date();
  const startToday = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const startTarget = new Date(dt.getFullYear(), dt.getMonth(), dt.getDate());
  const diffDays = Math.round((startToday - startTarget) / (1000 * 60 * 60 * 24));

  if (diffDays <= 0) return 'Today';
  if (diffDays === 1) return 'Yesterday';
  if (diffDays <= 7) return 'Previous 7 Days';
  return 'Older';
}

async function loadConversations() {
  try {
    const uid = encodeURIComponent(state.userId || 'default_user');
    const res = await fetch(`${API_BASE}/conversations?user_id=${uid}&limit=30`);
    if (res.ok) {
      const data = await res.json();
      state.conversations = Array.isArray(data.items) ? data.items : [];

      // Keep the user inside their active/today conversation across page refreshes unless + New Chat was clicked
      if (!state.activeConversationId && state.conversations.length > 0) {
        let isExplicitNewChat = false;
        let savedConvId = null;
        try {
          isExplicitNewChat = localStorage.getItem('mash_new_chat_mode') === '1';
          savedConvId = localStorage.getItem('mash_active_conversation_id');
        } catch (e) {}

        if (!isExplicitNewChat) {
          let target = savedConvId
            ? state.conversations.find(c => String(c._id || c.id || '') === String(savedConvId))
            : null;
          if (!target) {
            const latest = state.conversations[0];
            if (latest && getTimeBucketLabel(latest.updated_at || latest.created_at) === 'Today') {
              target = latest;
            }
          }
          if (target) {
            const targetId = String(target._id || target.id || '');
            const thread = document.getElementById('chatThread');
            const hasVisibleMessages = thread && thread.children.length > 0;
            if (targetId && !hasVisibleMessages) {
              await selectConversation(targetId, true);
              return;
            }
          }
        }
      }

      renderSidebarChats();
    }
  } catch (err) {}
}

function renderSidebarChats() {
  const listEl = document.getElementById('sidebarChatsList');
  if (!listEl) return;

  if (!state.conversations || state.conversations.length === 0) {
    listEl.innerHTML = '<div class="sidebar-chats-empty">No conversations yet</div>';
    return;
  }

  const groupsOrder = ['Today', 'Yesterday', 'Previous 7 Days', 'Older', 'Recent'];
  const grouped = {};
  for (const conv of state.conversations) {
    const bucket = getTimeBucketLabel(conv.updated_at || conv.created_at);
    if (!grouped[bucket]) grouped[bucket] = [];
    grouped[bucket].push(conv);
  }

  const sections = [];
  for (const label of groupsOrder) {
    const items = grouped[label];
    if (!items || items.length === 0) continue;
    sections.push(`<div class="sidebar-chat-group-label">${escapeHtml(label)}</div>`);
    for (const conv of items) {
      const id = String(conv._id || conv.id || '');
      const rawTitle = (conv.title || 'New Conversation').trim();
      const displayTitle = formatSidebarTitle(rawTitle);
      const isActive = state.activeConversationId && String(state.activeConversationId) === id;
      sections.push(`
        <div class="sidebar-chat-row ${isActive ? 'active' : ''}">
          <button type="button" class="sidebar-chat-item" onclick="selectConversation('${escapeHtml(id)}')" title="${escapeHtml(rawTitle)}">
            ${escapeHtml(displayTitle)}
          </button>
          <span class="sidebar-chat-actions">
            <button type="button" class="sidebar-chat-action" onclick="renameConversation('${escapeHtml(id)}', '${escapeHtml(displayTitle)}', event)" title="Rename chat" aria-label="Rename chat">&#9998;</button>
            <button type="button" class="sidebar-chat-del" onclick="deleteConversation('${escapeHtml(id)}', event)" title="Delete chat" aria-label="Delete chat">&times;</button>
          </span>
        </div>
      `);
    }
  }

  listEl.innerHTML = sections.join('');
}

async function renameConversation(convId, currentTitle, event) {
  if (event) {
    event.preventDefault();
    event.stopPropagation();
  }
  if (!convId) return;
  const nextTitle = window.prompt('Rename conversation:', currentTitle || '');
  if (!nextTitle || !nextTitle.trim()) return;

  try {
    const res = await fetch(`${API_BASE}/conversations/${encodeURIComponent(convId)}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title: nextTitle.trim() })
    });
    if (res.ok) {
      const conv = (state.conversations || []).find(c => String(c._id || c.id || '') === String(convId));
      if (conv) conv.title = nextTitle.trim();
      renderSidebarChats();
    }
  } catch (err) {}
}

async function deleteConversation(convId, event) {
  if (event) {
    event.preventDefault();
    event.stopPropagation();
  }
  if (!convId) return;

  try {
    const res = await fetch(`${API_BASE}/conversations/${encodeURIComponent(convId)}`, {
      method: 'DELETE'
    });
    if (!res.ok && res.status !== 404) return;
  } catch (err) {
    return;
  }

  state.conversations = (state.conversations || []).filter(
    c => String(c._id || c.id || '') !== String(convId)
  );

  if (state.activeConversationId && String(state.activeConversationId) === String(convId)) {
    clearChat(false);
    return;
  }

  renderSidebarChats();
}

function startSideRailClock() {
  let lastDateStr = '';
  let lastTimeStr = '';
  const updateClock = () => {
    const dateEl = document.getElementById('railClockDate');
    const timeEl = document.getElementById('railClockTime');
    const now = new Date();
    const dateStr = now.toLocaleDateString([], { weekday: 'short', month: 'short', day: 'numeric' });
    const timeStr = now.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
    if (dateEl && dateStr !== lastDateStr) {
      dateEl.textContent = dateStr;
      lastDateStr = dateStr;
    }
    if (timeEl && timeStr !== lastTimeStr) {
      timeEl.textContent = timeStr;
      lastTimeStr = timeStr;
    }
  };
  updateClock();
  setInterval(updateClock, 1000);
  window.addEventListener('focus', updateClock);
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) updateClock();
  });
}

function formatTimeDurationMs(ms) {
  const secs = Math.max(0, Math.round(Math.abs(ms) / 1000));
  if (secs < 60) return 'just now';
  const mins = Math.floor(secs / 60);
  if (mins < 60) return mins === 1 ? '1 min' : `${mins} mins`;
  const hrs = secs / 3600;
  if (hrs < 48) {
    const h = Math.max(1, Math.round(hrs));
    return h === 1 ? '1 hr' : `${h} hrs`;
  }
  const days = Math.floor(secs / 86400);
  const remH = Math.round((secs % 86400) / 3600);
  if (days <= 7 && remH > 0) return `${days}d ${remH}h`;
  return days === 1 ? '1 day' : `${days} days`;
}

function getItemTimelineSpan(item) {
  const serverAgo = (item?.set_ago_label || '').trim();
  const serverLeft = (item?.time_left_label || '').trim();
  const now = new Date();

  let setAgo = serverAgo;
  let createdDt = null;
  if (item?.created_at) {
    const parsed = new Date(item.created_at);
    if (!Number.isNaN(parsed.getTime())) {
      createdDt = parsed;
      const elapsed = now.getTime() - parsed.getTime();
      setAgo = elapsed < 60000 ? 'Set just now' : `Set ${formatTimeDurationMs(elapsed)} ago`;
    }
  }

  let timeLeft = serverLeft;
  const evDate = String(item?.event_date || '').trim();
  if (/^\d{4}-\d{2}-\d{2}$/.test(evDate)) {
    const [yy, mm, dd] = evDate.split('-').map(Number);
    let hh = now.getHours();
    let mi = now.getMinutes();
    const et = String(item?.event_time || '').trim().toLowerCase();
    const mHm = et.match(/^(\d{1,2}):(\d{2})$/);
    if (mHm) {
      hh = Math.max(0, Math.min(23, Number(mHm[1])));
      mi = Math.max(0, Math.min(59, Number(mHm[2])));
    } else if (et.includes('morning')) {
      hh = 9; mi = 0;
    } else if (et.includes('afternoon')) {
      hh = 14; mi = 0;
    } else if (et.includes('evening')) {
      hh = 18; mi = 0;
    } else if (et.includes('night')) {
      hh = 20; mi = 0;
    } else if (createdDt) {
      hh = createdDt.getHours();
      mi = createdDt.getMinutes();
    }
    const targetDt = new Date(yy, mm - 1, dd, hh, mi, 0, 0);
    const diff = targetDt.getTime() - now.getTime();
    if (diff >= 60000) timeLeft = `${formatTimeDurationMs(diff)} left`;
    else if (diff >= 0) timeLeft = 'Due now';
    else timeLeft = `Passed ${formatTimeDurationMs(Math.abs(diff))} ago`;
  }

  const combined = timeLeft
    ? `${setAgo || 'Set recently'} → ${timeLeft}`
    : (setAgo || '');
  return { setAgo, timeLeft, combined };
}

function renderSideTodoList(events = []) {
  const listEl = document.getElementById('railTodoList');
  const countEl = document.getElementById('railTodoCount');
  if (!listEl) return;

  const items = Array.isArray(events) ? events : [];
  if (countEl) countEl.textContent = items.length;

  if (items.length === 0) {
    listEl.innerHTML = '<div class="rail-todo-empty">No tasks yet. Tell MASH about upcoming exams, goals, or add one above.</div>';
    return;
  }

  listEl.innerHTML = items.map(ev => {
    const id = String(ev.id || '');
    const badge = String(ev.timing_badge || 'TASK');
    const isUrgent = badge === 'TODAY' || badge === 'TOMORROW';
    const text = String(ev.memory_text || '').trim();
    const evTime = ev.event_time ? ` · ${ev.event_time}` : '';
    const span = getItemTimelineSpan(ev);
    const badgeSuffix = span.timeLeft ? ` · ${span.timeLeft}` : evTime;
    return `
      <div class="rail-todo-item">
        <button type="button" class="rail-todo-check" onclick="completeTodoItem('${escapeHtml(id)}')" title="Mark done & remove">&check;</button>
        <button type="button" class="rail-todo-main" onclick="quickSend('Help me prepare for: ${escapeHtml(text)}')" title="Ask MASH to help with this">
          <span class="rail-todo-badge ${isUrgent ? 'urgent' : ''}">${escapeHtml(badge)}${escapeHtml(badgeSuffix)}</span>
          <span class="rail-todo-text">${escapeHtml(text)}</span>
          ${span.combined ? `<span class="rail-todo-span">${escapeHtml(span.combined)}</span>` : ''}
        </button>
      </div>
    `;
  }).join('');
}

async function handleQuickTodoAdd(e) {
  if (e) e.preventDefault();
  const input = document.getElementById('railTodoInput');
  const text = (input?.value || '').trim();
  if (!text) return;
  input.value = '';

  let stored = false;
  try {
    const res = await fetch(`${API_BASE}/memory/process`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ content: text, user_id: state.userId || 'default_user' })
    });
    if (res.ok) {
      const data = await res.json();
      stored = Boolean(data.stored);
    }
  } catch (err) {}

  if (!stored) {
    try {
      await fetch(`${API_BASE}/memories`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          content: text,
          memory_type: 'EPISODIC',
          category: 'todo',
          importance_score: 0.9,
          persistence_score: 0.85,
          usefulness_score: 0.95,
          user_id: state.userId || 'default_user',
          reason: 'User added to-do reminder from side rail'
        })
      });
    } catch (err) {}
  }

  await loadMemories();
  await loadAssistantBriefing();
  loadGraph();
}

async function completeTodoItem(memoryId) {
  if (!memoryId) return;
  try {
    await fetch(`${API_BASE}/memories/${encodeURIComponent(memoryId)}`, { method: 'DELETE' });
  } catch (err) {}
  state.allMemories = state.allMemories.filter(m => m.id !== memoryId);
  renderVault();
  loadAssistantBriefing();
  loadGraph();
  loadTelemetry();
}

async function loadAssistantBriefing() {
  const titleEl = document.getElementById('heroGreetingTitle');
  const subtitleEl = document.getElementById('heroGreetingSubtitle');
  const promptsEl = document.getElementById('heroPromptRow');

  try {
    const uid = encodeURIComponent(state.userId || 'default_user');
    const resolved = resolveUserDisplayName();
    const nameParam = resolved && resolved !== 'Guest' ? `&display_name=${encodeURIComponent(resolved)}` : '';
    const res = await fetch(`${API_BASE}/assistant/briefing?user_id=${uid}${nameParam}`);
    if (!res.ok) return;
    const data = await res.json();

    if (titleEl) {
      const options = Array.isArray(data.greeting_options) && data.greeting_options.length > 0
        ? data.greeting_options
        : (data.greeting ? [data.greeting] : []);
      const nonRepeat = options.filter(g => g !== state.lastGreeting);
      const pool = nonRepeat.length > 0 ? nonRepeat : options;
      const chosen = pool.length > 0 ? pool[Math.floor(Math.random() * pool.length)] : data.greeting;
      if (chosen) {
        state.lastGreeting = chosen;
        titleEl.textContent = chosen;
      }
    }
    if (subtitleEl && data.subtitle) {
      subtitleEl.textContent = data.subtitle;
    }

    renderSideTodoList(data.upcoming_events || []);

    if (promptsEl && Array.isArray(data.suggested_options) && data.suggested_options.length > 0) {
      promptsEl.innerHTML = data.suggested_options.slice(0, 4).map(opt => `
        <button type="button" class="hero-prompt-pill" onclick="quickSend('${escapeHtml(opt.prompt || opt.label)}')">${escapeHtml(opt.label)}</button>
      `).join('');
    }
  } catch (err) {}
}

async function selectConversation(convId, skipSwitchTab = false) {
  if (!convId) return;
  state.activeConversationId = convId;
  try {
    localStorage.setItem('mash_active_conversation_id', String(convId));
    localStorage.removeItem('mash_new_chat_mode');
  } catch (e) {}
  if (!skipSwitchTab) {
    switchTab('chat');
  }
  renderSidebarChats();

  const thread = document.getElementById('chatThread');
  const studio = document.getElementById('chatStudioContainer');
  if (thread) thread.innerHTML = '';

  try {
    const res = await fetch(`${API_BASE}/conversations/${encodeURIComponent(convId)}/messages?limit=100`);
    if (res.ok) {
      const data = await res.json();
      const msgs = Array.isArray(data.items) ? data.items : [];
      if (msgs.length === 0) {
        if (studio) studio.classList.add('is-empty');
      } else {
        for (const msg of msgs) {
          const role = msg.role === 'user' ? 'user' : 'assistant';
          appendChatMessage(role, msg.content || '', false, null);
        }
      }
      return;
    }
  } catch (err) {}

  if (studio) studio.classList.add('is-empty');
}

async function initAuthSession() {
  const token = localStorage.getItem('mash_auth_token') || '';
  if (token) {
    state.authToken = token;
    try {
      const res = await fetch(`${API_BASE}/auth/me`, {
        headers: { Authorization: `Bearer ${token}` }
      });
      if (res.ok) {
        const data = await res.json();
        if (data.authenticated && data.user) {
          applyAuthenticatedUser(data.user, token);
          return;
        }
      }
    } catch (err) {}
    localStorage.removeItem('mash_auth_token');
    state.authToken = '';
  }

  state.authUser = null;
  state.isAuthenticated = false;
  updateAuthUI();

  if (sessionStorage.getItem('mash_guest_dismissed') !== '1') {
    openAuthModal('login');
  }
}

function applyAuthenticatedUser(user, token) {
  state.authToken = token || state.authToken || '';
  state.authUser = user;
  state.isAuthenticated = true;
  state.userId = user.user_id || user.username || 'default_user';
  state.profileName = user.display_name || user.username || '';
  if (state.authToken) localStorage.setItem('mash_auth_token', state.authToken);
  localStorage.setItem('mash_user_id', state.userId);
  if (state.profileName) localStorage.setItem('mash_profile_name', state.profileName);
  applyUserProfileUI();
  updateAuthUI();
}

function updateAuthUI() {
  const topBtn = document.getElementById('topAuthBtn');
  const topLabel = document.getElementById('topAuthLabel');
  const acctStatus = document.getElementById('settingsAccountStatus');
  const loginBtn = document.getElementById('settingsLoginBtn');
  const logoutBtn = document.getElementById('settingsLogoutBtn');

  if (state.isAuthenticated && state.authUser) {
    const uname = state.authUser.username || state.profileName || 'Account';
    if (topBtn) topBtn.classList.add('signed-in');
    if (topLabel) topLabel.textContent = `@${uname}`;
    if (acctStatus) acctStatus.textContent = `Signed in as @${uname}`;
    if (loginBtn) loginBtn.textContent = 'Switch Account';
    if (logoutBtn) logoutBtn.style.display = 'inline-flex';
  } else {
    if (topBtn) topBtn.classList.remove('signed-in');
    if (topLabel) topLabel.textContent = 'Sign In';
    if (acctStatus) acctStatus.textContent = 'Using Guest workspace';
    if (loginBtn) loginBtn.textContent = 'Sign In / Create Account';
    if (logoutBtn) logoutBtn.style.display = 'none';
  }
}

function openAuthModal(mode = 'login') {
  switchAuthMode(mode);
  const errEl = document.getElementById('authError');
  if (errEl) {
    errEl.style.display = 'none';
    errEl.textContent = '';
  }
  const modal = document.getElementById('authModal');
  if (modal) modal.classList.add('open');
  setTimeout(() => document.getElementById('authUsername')?.focus(), 40);
}

function switchAuthMode(mode = 'login') {
  state.authMode = mode === 'register' ? 'register' : 'login';
  const isReg = state.authMode === 'register';
  document.getElementById('authTabLogin')?.classList.toggle('active', !isReg);
  document.getElementById('authTabRegister')?.classList.toggle('active', isReg);
  const titleEl = document.getElementById('authModalTitle');
  const submitEl = document.getElementById('authSubmitBtn');
  const dispWrap = document.getElementById('authDisplayNameWrap');
  const pwInput = document.getElementById('authPassword');
  const errEl = document.getElementById('authError');
  if (titleEl) titleEl.textContent = isReg ? 'Create MASH Account' : 'Sign In to MASH';
  if (submitEl) submitEl.textContent = isReg ? 'Create Account' : 'Sign In';
  if (dispWrap) dispWrap.style.display = isReg ? 'block' : 'none';
  if (pwInput) pwInput.setAttribute('autocomplete', isReg ? 'new-password' : 'current-password');
  if (errEl) {
    errEl.style.display = 'none';
    errEl.textContent = '';
  }
}

async function handleAuthSubmit(e) {
  if (e) e.preventDefault();
  const username = (document.getElementById('authUsername')?.value || '').trim();
  const password = document.getElementById('authPassword')?.value || '';
  const displayName = (document.getElementById('authDisplayName')?.value || '').trim();
  const errEl = document.getElementById('authError');
  const submitEl = document.getElementById('authSubmitBtn');

  if (!username || !password) return;
  if (errEl) {
    errEl.style.display = 'none';
    errEl.textContent = '';
  }
  if (submitEl) {
    submitEl.disabled = true;
    submitEl.textContent = state.authMode === 'register' ? 'Creating...' : 'Signing In...';
  }

  try {
    const endpoint = state.authMode === 'register' ? '/auth/register' : '/auth/login';
    const payload = state.authMode === 'register'
      ? { username, password, display_name: displayName }
      : { username, password };
    const res = await fetch(`${API_BASE}${endpoint}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok || !data.token || !data.user) {
      throw new Error(data.detail || 'Authentication failed.');
    }

    sessionStorage.setItem('mash_guest_dismissed', '1');
    localStorage.removeItem('mash_active_conversation_id');
    state.activeConversationId = null;
    applyAuthenticatedUser(data.user, data.token);
    document.getElementById('authPassword').value = '';
    closeModal('authModal');
    reloadWorkspaceForCurrentUser();
  } catch (err) {
    if (errEl) {
      errEl.textContent = err.message || 'Unable to sign in.';
      errEl.style.display = 'block';
    }
  } finally {
    if (submitEl) {
      submitEl.disabled = false;
      submitEl.textContent = state.authMode === 'register' ? 'Create Account' : 'Sign In';
    }
  }
}

function continueAsGuest() {
  sessionStorage.setItem('mash_guest_dismissed', '1');
  closeModal('authModal');
}

async function logoutUser() {
  const tok = state.authToken || localStorage.getItem('mash_auth_token') || '';
  if (tok) {
    try {
      await fetch(`${API_BASE}/auth/logout`, {
        method: 'POST',
        headers: { Authorization: `Bearer ${tok}` }
      });
    } catch (err) {}
  }
  localStorage.removeItem('mash_auth_token');
  localStorage.removeItem('mash_profile_name');
  localStorage.removeItem('mash_active_conversation_id');
  localStorage.setItem('mash_user_id', 'default_user');
  state.authToken = '';
  state.authUser = null;
  state.isAuthenticated = false;
  state.profileName = '';
  state.userId = 'default_user';
  state.activeConversationId = null;
  applyUserProfileUI();
  updateAuthUI();
  closeModal('settingsModal');
  reloadWorkspaceForCurrentUser();
}

function reloadWorkspaceForCurrentUser() {
  const thread = document.getElementById('chatThread');
  const studio = document.getElementById('chatStudioContainer');
  if (thread) thread.innerHTML = '';
  if (studio) studio.classList.add('is-empty');
  loadMemories();
  loadConversations();
  loadGraph();
  loadAssistantBriefing();
  loadTelemetry();
}

async function probeLocalPcOllama() {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 1200);
  try {
    const res = await fetch('http://127.0.0.1:11434/api/tags', { signal: controller.signal });
    if (res.ok) {
      const data = await res.json();
      const models = Array.isArray(data.models)
        ? data.models.map(m => m.name || m.model).filter(Boolean)
        : [];
      state.localPcOllama = { checked: true, available: true, models };
      return state.localPcOllama;
    }
  } catch (err) {}
  finally {
    clearTimeout(timer);
  }
  state.localPcOllama = { checked: true, available: false, models: [] };
  return state.localPcOllama;
}

function populateSettingsProviderControls(data) {
  const provSelect = document.getElementById('settingLlmProvider');
  if (!provSelect) return;

  const backendOllama = Boolean(data.ollama_available);
  const pcOllama = Boolean(state.localPcOllama?.available);
  const hasOllamaAnywhere = backendOllama || pcOllama;
  const geminiAvail = Boolean(data.gemini_available);
  const groqAvail = Boolean(data.groq_available);
  const configured = data.configured_provider || 'auto';

  const options = [
    { value: 'auto', label: 'Auto (Ollama on PC → Gemini Cloud)', disabled: false },
    {
      value: 'ollama',
      label: backendOllama
        ? 'Local Ollama (Detected on this PC)'
        : (pcOllama ? 'Local Ollama (On PC — run locally to connect)' : 'Local Ollama (Not detected on PC)'),
      disabled: !backendOllama && configured !== 'ollama'
    },
    {
      value: 'gemini',
      label: geminiAvail ? 'Google Gemini (Cloud)' : 'Google Gemini (API Key Missing)',
      disabled: !geminiAvail && configured !== 'gemini'
    }
  ];
  if (groqAvail || configured === 'groq') {
    options.push({ value: 'groq', label: 'Groq (Cloud)', disabled: !groqAvail && configured !== 'groq' });
  }

  provSelect.innerHTML = options.map(opt => (
    `<option value="${escapeHtml(opt.value)}"${opt.disabled ? ' disabled' : ''}>${escapeHtml(opt.label)}</option>`
  )).join('');

  const activeChoice = options.some(o => o.value === configured) ? configured : (data.active_provider || 'auto');
  provSelect.value = activeChoice;
  state.llmProvider = activeChoice;

  onSettingsProviderChange(hasOllamaAnywhere);
}

function onSettingsProviderChange(hasOllamaHint = null) {
  const provSelect = document.getElementById('settingLlmProvider');
  const modelSelect = document.getElementById('settingOllamaModel');
  const statusBadge = document.getElementById('settingsOllamaStatus');
  const hintEl = document.getElementById('settingsProviderHint');
  const endpointBadge = document.getElementById('settingsEndpointBadge');
  if (!provSelect || !modelSelect) return;

  const data = state.modelsInfo || {};
  const selectedProv = provSelect.value || 'auto';
  const backendOllama = Boolean(data.ollama_available);
  const pcOllama = Boolean(state.localPcOllama?.available);
  const geminiModels = Array.isArray(data.gemini_models) && data.gemini_models.length
    ? data.gemini_models
    : ['gemini-2.5-flash', 'gemini-2.0-flash', 'gemini-flash-latest'];
  const ollamaModels = Array.isArray(data.ollama_models) && data.ollama_models.length
    ? data.ollama_models
    : (Array.isArray(state.localPcOllama?.models) && state.localPcOllama.models.length
      ? state.localPcOllama.models
      : ['llama3.2:latest']);
  const groqModels = Array.isArray(data.groq_models) && data.groq_models.length
    ? data.groq_models
    : ['llama-3.3-70b-versatile', 'llama-3.1-8b-instant'];

  let list = [];
  if (selectedProv === 'gemini') {
    list = geminiModels;
    if (statusBadge) statusBadge.textContent = data.gemini_available ? 'Ready' : 'No Key';
    if (endpointBadge) endpointBadge.textContent = 'Cloud API (Gemini)';
  } else if (selectedProv === 'groq') {
    list = groqModels;
    if (statusBadge) statusBadge.textContent = data.groq_available ? 'Ready' : 'No Key';
    if (endpointBadge) endpointBadge.textContent = 'Cloud API (Groq)';
  } else if (selectedProv === 'ollama') {
    list = ollamaModels;
    if (statusBadge) statusBadge.textContent = backendOllama ? 'Connected' : 'Offline';
    if (endpointBadge) endpointBadge.textContent = data.endpoint || 'http://127.0.0.1:11434';
  } else {
    // Auto: show Ollama models first if connected locally, else Gemini models
    list = backendOllama ? [...ollamaModels, ...geminiModels] : (data.gemini_available ? geminiModels : ollamaModels);
    if (statusBadge) statusBadge.textContent = data.connected ? 'Connected' : 'Offline';
    if (endpointBadge) endpointBadge.textContent = data.endpoint || (backendOllama ? 'http://127.0.0.1:11434' : 'Cloud API');
  }

  const activeRaw = String(data.active_model || state.systemStatus.model || '');
  const activeClean = activeRaw.includes(':') && ['gemini', 'groq', 'openai'].includes(activeRaw.split(':')[0].toLowerCase())
    ? activeRaw.split(':').slice(1).join(':')
    : activeRaw;
  if (activeClean && list.includes(activeClean)) {
    // Keep active highlighted first
  } else if (activeClean && (selectedProv === data.active_provider || selectedProv === 'auto')) {
    list = [activeClean, ...list.filter(m => m !== activeClean)];
  }
  if (list.length === 0) list = ['llama3.2:latest'];

  modelSelect.innerHTML = list.map(m => `<option value="${escapeHtml(m)}">${escapeHtml(m)}</option>`).join('');
  if (activeClean && list.includes(activeClean)) {
    modelSelect.value = activeClean;
  }

  if (hintEl) {
    if (!backendOllama && pcOllama) {
      hintEl.textContent = 'Ollama detected on your PC! Open http://127.0.0.1:8000 locally (or set OLLAMA_HOST tunnel) to switch this workspace directly to Local Ollama.';
      hintEl.style.display = 'block';
    } else if (backendOllama && data.gemini_available) {
      hintEl.textContent = 'Both Local Ollama (this PC) and Google Gemini (Cloud) are ready — switch anytime.';
      hintEl.style.display = 'block';
    } else if (!backendOllama && !pcOllama) {
      hintEl.textContent = 'Local Ollama was not detected on this PC. Using Google Gemini (Cloud).';
      hintEl.style.display = 'block';
    } else {
      hintEl.style.display = 'none';
    }
  }
}

async function openSettingsModal() {
  const nameInput = document.getElementById('settingProfileName');
  const idInput = document.getElementById('settingUserId');
  const modelSelect = document.getElementById('settingOllamaModel');
  const statusBadge = document.getElementById('settingsOllamaStatus');
  if (nameInput) nameInput.value = resolveUserDisplayName() === 'Guest' ? '' : resolveUserDisplayName();
  if (idInput) {
    idInput.value = state.userId || 'default_user';
    idInput.readOnly = Boolean(state.isAuthenticated);
    idInput.title = state.isAuthenticated ? 'Managed by your signed-in account' : 'Custom Guest isolation ID';
  }
  updateAuthUI();

  const modal = document.getElementById('settingsModal');
  if (modal) modal.classList.add('open');

  if (modelSelect) {
    const current = state.systemStatus.model || 'llama3.2:latest';
    modelSelect.innerHTML = `<option value="${escapeHtml(current)}">${escapeHtml(current)}</option>`;
    modelSelect.value = current;
    if (statusBadge) statusBadge.textContent = state.systemStatus.ollama ? 'Connected' : 'Checking...';
    try {
      const [modelsRes] = await Promise.all([
        fetch(`${API_BASE}/models`),
        probeLocalPcOllama()
      ]);
      if (modelsRes.ok) {
        const data = await modelsRes.json();
        state.modelsInfo = data;
        state.systemStatus.model = data.active_model || current;
        state.systemStatus.ollama = !!data.connected;
        populateSettingsProviderControls(data);
        return;
      }
    } catch (err) {
      if (statusBadge) statusBadge.textContent = 'Offline';
    }
  }
}

function restoreUserProfile() {
  const savedName = localStorage.getItem('mash_profile_name');
  const savedUserId = localStorage.getItem('mash_user_id');
  state.profileName = savedName && savedName.trim() ? savedName.trim() : '';
  state.userId = savedUserId && savedUserId.trim() ? savedUserId.trim() : 'default_user';
  applyUserProfileUI();
}

function resolveUserDisplayName() {
  if (state.profileName && state.profileName.trim() && state.profileName !== 'MASH Workspace') {
    return state.profileName.trim();
  }
  // Auto-detect user's name from stored semantic identity memory if available
  for (const mem of state.allMemories || []) {
    const text = (mem.content || mem.memory_text || '').trim();
    const cat = (mem.category || '').toLowerCase();
    const m1 = text.match(/(?:user'?s?\s+name\s+is|my\s+name\s+is|call\s+me)\s+([A-Za-z][A-Za-z\s]{1,24})/i);
    if (m1 && m1[1]) return m1[1].trim();
    if ((mem.memory_type || '').toLowerCase() === 'semantic' && (cat.includes('identity') || cat.includes('name') || /^[A-Z][a-z]{1,20}$/.test(text))) {
      return text;
    }
  }
  return 'Guest';
}

function applyUserProfileUI() {
  const nameEl = document.getElementById('userDisplayName');
  const badgeEl = document.getElementById('userAvatarBadge');

  const displayName = resolveUserDisplayName();
  const words = displayName.trim().split(/\s+/);
  const initials = words.length >= 2
    ? (words[0][0] + words[1][0]).toUpperCase()
    : displayName.slice(0, 1).toUpperCase();

  if (nameEl) nameEl.textContent = displayName;
  if (badgeEl) badgeEl.textContent = initials || 'G';
}

async function saveUserProfile() {
  const nameInput = document.getElementById('settingProfileName');
  const idInput = document.getElementById('settingUserId');
  const provSelect = document.getElementById('settingLlmProvider');
  const modelSelect = document.getElementById('settingOllamaModel');
  const newName = (nameInput?.value || '').trim();
  const prevUserId = state.userId || 'default_user';
  const newUserId = state.isAuthenticated
    ? prevUserId
    : ((idInput?.value || '').trim() || 'default_user');
  const selectedProvider = (provSelect?.value || state.llmProvider || 'auto').trim();
  const selectedModel = (modelSelect?.value || '').trim();

  if (selectedProvider !== state.llmProvider || (selectedModel && selectedModel !== state.systemStatus.model)) {
    try {
      const res = await fetch(`${API_BASE}/models/select`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ provider: selectedProvider, model: selectedModel || undefined })
      });
      if (res.ok) {
        const data = await res.json();
        state.modelsInfo = data;
        state.llmProvider = data.configured_provider || selectedProvider;
        state.systemStatus.model = data.active_model || selectedModel;
        state.systemStatus.ollama = !!data.connected;
      }
    } catch (err) {}
  }

  state.profileName = newName;
  state.userId = newUserId;
  if (newName) {
    localStorage.setItem('mash_profile_name', newName);
  } else {
    localStorage.removeItem('mash_profile_name');
  }
  localStorage.setItem('mash_user_id', newUserId);
  applyUserProfileUI();
  if (newUserId !== prevUserId) {
    state.activeConversationId = null;
    clearChat();
    loadConversations();
    loadMemories();
    loadGraph();
    loadTelemetry();
  } else {
    loadAssistantBriefing();
  }
  refreshStatus();
  closeModal('settingsModal');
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

  // 4. Settings Modal Badges & Status
  const settingsStatus = document.getElementById('settingsOllamaStatus');
  if (settingsStatus) settingsStatus.textContent = isOllama ? 'Connected' : 'Offline';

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

  // Multi-modal attachment pickers (Files, Images, Folders) + Paste + Drag/Drop
  const fileInput = document.getElementById('chatFileInput');
  const imageInput = document.getElementById('chatImageInput');
  const folderInput = document.getElementById('chatFolderInput');
  if (fileInput) {
    fileInput.addEventListener('change', (e) => {
      addAttachments(e.target.files);
      fileInput.value = '';
    });
  }
  if (imageInput) {
    imageInput.addEventListener('change', (e) => {
      addAttachments(e.target.files, 'image');
      imageInput.value = '';
    });
  }
  if (folderInput) {
    folderInput.addEventListener('change', (e) => {
      addAttachments(e.target.files);
      folderInput.value = '';
    });
  }

  // Clipboard image paste (Ctrl+V)
  input.addEventListener('paste', (e) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    const pastedImages = [];
    for (const item of items) {
      if (item.kind === 'file' && item.type.startsWith('image/')) {
        const f = item.getAsFile();
        if (f) pastedImages.push(f);
      }
    }
    if (pastedImages.length > 0) {
      e.preventDefault();
      addAttachments(pastedImages, 'image');
    }
  });

  // Drag & drop files/images/folders onto composer
  const chatForm = document.getElementById('chatForm');
  const studio = document.getElementById('chatStudioContainer');
  const dropZone = studio || chatForm;
  if (dropZone && chatForm) {
    ['dragenter', 'dragover'].forEach(evt => {
      dropZone.addEventListener(evt, (e) => {
        e.preventDefault();
        chatForm.classList.add('drag-over');
      });
    });
    ['dragleave', 'drop'].forEach(evt => {
      dropZone.addEventListener(evt, (e) => {
        e.preventDefault();
        chatForm.classList.remove('drag-over');
      });
    });
    dropZone.addEventListener('drop', async (e) => {
      const items = e.dataTransfer?.items;
      if (items && items.length && typeof items[0].webkitGetAsEntry === 'function') {
        const collected = [];
        const walkEntry = (entry, prefix = '') => new Promise(resolve => {
          if (entry.isFile) {
            entry.file(f => {
              collected.push({ file: f, relPath: prefix ? `${prefix}/${f.name}` : f.name });
              resolve();
            }, () => resolve());
          } else if (entry.isDirectory) {
            const reader = entry.createReader();
            const dirName = prefix ? `${prefix}/${entry.name}` : entry.name;
            reader.readEntries(async entries => {
              for (const child of entries) {
                await walkEntry(child, dirName);
              }
              resolve();
            }, () => resolve());
          } else {
            resolve();
          }
        });
        for (const item of items) {
          const entry = item.webkitGetAsEntry();
          if (entry) await walkEntry(entry);
        }
        if (collected.length > 0) {
          addAttachmentEntries(collected);
          return;
        }
      }
      if (e.dataTransfer?.files?.length) {
        addAttachments(e.dataTransfer.files);
      }
    });
  }

  document.addEventListener('click', (e) => {
    const wrap = document.getElementById('attachMenuWrap');
    const pop = document.getElementById('attachPopover');
    if (pop && wrap && !wrap.contains(e.target)) {
      pop.style.display = 'none';
    }
  });
}

function toggleAttachMenu(event) {
  if (event) {
    event.preventDefault();
    event.stopPropagation();
  }
  const pop = document.getElementById('attachPopover');
  if (!pop) return;
  pop.style.display = pop.style.display === 'none' ? 'flex' : 'none';
}

function triggerFilePicker(kind) {
  const pop = document.getElementById('attachPopover');
  if (pop) pop.style.display = 'none';
  const idMap = {
    files: 'chatFileInput',
    images: 'chatImageInput',
    folder: 'chatFolderInput'
  };
  const el = document.getElementById(idMap[kind] || 'chatFileInput');
  if (el) el.click();
}

function addAttachments(fileList, forcedKind = null) {
  if (!fileList || !fileList.length) return;
  const entries = Array.from(fileList).map(f => ({
    file: f,
    relPath: f.webkitRelativePath || f.name
  }));
  addAttachmentEntries(entries, forcedKind);
}

function addAttachmentEntries(entries, forcedKind = null) {
  const imageExts = /\.(png|jpe?g|webp|gif|bmp)$/i;
  for (const item of entries) {
    if (state.pendingAttachments.length >= 40) break;
    const f = item.file;
    const relPath = item.relPath || f.name;
    // Skip noise/hidden VCS/venv folders when picking a whole folder
    if (/(^|\/)(\.git|\.venv|node_modules|__pycache__)\//i.test(relPath)) continue;
    const isImage = forcedKind === 'image' || (f.type && f.type.startsWith('image/')) || imageExts.test(f.name);
    const previewUrl = isImage ? URL.createObjectURL(f) : null;
    state.pendingAttachments.push({
      file: f,
      relPath,
      kind: isImage ? 'image' : 'file',
      previewUrl
    });
  }
  renderPendingAttachments();
  const input = document.getElementById('chatInput');
  if (input) input.focus();
}

function removeAttachment(idx) {
  const removed = state.pendingAttachments.splice(idx, 1)[0];
  if (removed?.previewUrl) URL.revokeObjectURL(removed.previewUrl);
  renderPendingAttachments();
}

function clearPendingAttachments(revoke = true) {
  if (revoke) {
    for (const att of state.pendingAttachments) {
      if (att.previewUrl) URL.revokeObjectURL(att.previewUrl);
    }
  }
  state.pendingAttachments = [];
  renderPendingAttachments();
}

function renderPendingAttachments() {
  const bar = document.getElementById('composerAttachments');
  if (!bar) return;
  if (!state.pendingAttachments.length) {
    bar.style.display = 'none';
    bar.innerHTML = '';
    return;
  }
  bar.style.display = 'flex';
  const items = state.pendingAttachments;
  if (items.length > 6 && !items.some(i => i.kind === 'image')) {
    const firstRoot = (items[0].relPath || '').split('/')[0] || 'Folder';
    bar.innerHTML = `
      <div class="att-chip">
        <span class="att-name">${escapeHtml(firstRoot)} (${items.length} files)</span>
        <button type="button" class="att-remove" onclick="clearPendingAttachments()" title="Remove all">&times;</button>
      </div>
    `;
    return;
  }
  bar.innerHTML = items.slice(0, 8).map((att, idx) => `
    <div class="att-chip" title="${escapeHtml(att.relPath)}">
      ${att.previewUrl ? `<img class="att-thumb" src="${escapeHtml(att.previewUrl)}" alt="">` : ''}
      <span class="att-name">${escapeHtml(att.relPath.split('/').pop())}</span>
      <button type="button" class="att-remove" onclick="removeAttachment(${idx})" title="Remove">&times;</button>
    </div>
  `).join('') + (items.length > 8 ? `<div class="att-chip"><span class="att-name">+${items.length - 8} more</span><button type="button" class="att-remove" onclick="clearPendingAttachments()" title="Clear all">&times;</button></div>` : '');
}

function initHeaderActions() {
  const notifBtn = document.getElementById('btnNotifications');
  if (notifBtn) {
    notifBtn.addEventListener('click', () => switchTab('telemetry'));
  }
  const themeBtn = document.getElementById('btnThemeToggle');
  if (themeBtn) {
    themeBtn.addEventListener('click', () => {
      const isLight = document.body.classList.toggle('high-contrast-studio');
      document.documentElement.style.colorScheme = isLight ? 'light' : 'dark';
      localStorage.setItem('mash_theme', isLight ? 'light' : 'dark');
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
  if (state.isThinking) return;
  const input = document.getElementById('chatInput');
  const sendBtn = document.getElementById('chatSendBtn');
  const text = input.value.trim();
  const attachments = state.pendingAttachments.slice();
  if (!text && attachments.length === 0) return;

  const welcome = document.getElementById('chatWelcomeCard');
  if (welcome) welcome.style.display = 'none';

  appendChatMessage('user', text || 'Analyze attached items', false, attachments.length ? { attachments } : null);
  input.value = '';
  input.style.height = 'auto';
  clearPendingAttachments(false);

  // State: thinking & pulsing 3D model
  state.isThinking = true;
  setOrbState('thinking');

  // Disabled loading state
  if (sendBtn) sendBtn.disabled = true;
  const typingId = appendChatMessage('assistant', 'Loading…', true);

  try {
    // Reuse today's active chat if user hasn't clicked + New Chat, otherwise let /chat create one atomically
    if (!state.activeConversationId) {
      let isExplicitNewChat = false;
      try {
        isExplicitNewChat = localStorage.getItem('mash_new_chat_mode') === '1';
      } catch (err) {}
      if (!isExplicitNewChat && Array.isArray(state.conversations) && state.conversations.length > 0) {
        const latest = state.conversations[0];
        if (latest && getTimeBucketLabel(latest.updated_at || latest.created_at) === 'Today') {
          state.activeConversationId = String(latest._id || latest.id || '');
        }
      }
    }

    let res;
    if (attachments.length > 0) {
      const formData = new FormData();
      formData.append('content', text);
      if (state.activeConversationId) {
        formData.append('conversation_id', state.activeConversationId);
      }
      formData.append('user_id', state.userId || 'default_user');
      formData.append('relative_paths', JSON.stringify(attachments.map(a => a.relPath || a.file.name)));
      for (const att of attachments) {
        formData.append('files', att.file, att.file.name);
      }
      res = await fetch(`${API_BASE}/chat/multimodal`, {
        method: 'POST',
        body: formData
      });
    } else {
      const payload = {
        content: text,
        user_id: state.userId || 'default_user'
      };
      if (state.activeConversationId) {
        payload.conversation_id = state.activeConversationId;
      }

      res = await fetch(`${API_BASE}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
    }

    if (res.ok) {
      const data = await res.json();
      if (data.conversation_id) {
        state.activeConversationId = data.conversation_id;
        try {
          localStorage.setItem('mash_active_conversation_id', String(data.conversation_id));
          localStorage.removeItem('mash_new_chat_mode');
        } catch (err) {}
        loadConversations();
      }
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
        loadAssistantBriefing();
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

  const responseText = decision === 'LONG_TERM'
    ? `Got it — memory updated with "${text}".`
    : 'Hey! How can I help you today?';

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

  // Transition home screen to active conversation layout
  const studio = document.getElementById('chatStudioContainer');
  if (studio) studio.classList.remove('is-empty');
  const stage = document.getElementById('particleWaveStage');
  if (stage) stage.classList.add('has-chat');

  const bubble = document.createElement('div');
  bubble.className = 'chat-bubble';

  if (isTyping) {
    bubble.innerHTML = `
      <div class="assistant-msg-row">
        <div class="assistant-avatar">M</div>
        <div class="assistant-body">
          <div class="typing-indicator">
            <span class="typing-dots"><span></span><span></span><span></span></span>
            <span>${escapeHtml(content)}</span>
          </div>
        </div>
      </div>
    `;
  } else if (role === 'assistant') {
    const row = document.createElement('div');
    row.className = 'assistant-msg-row';
    const av = document.createElement('div');
    av.className = 'assistant-avatar';
    av.textContent = 'M';
    const body = document.createElement('div');
    body.className = 'assistant-body';
    body.innerHTML = formatMarkdown(content);

    // Subtle inline memory note: hidden for default temporary/casual chats;
    // shown compactly only when a long-term memory is saved or memories are recalled.
    if (meta && (meta.memory_processing || (meta.memories_used && meta.memories_used.length > 0))) {
      const proc = meta.memory_processing || {};
      const decision = (proc.decision || (proc.stored ? 'LONG_TERM' : 'TEMPORARY')).toUpperCase();
      const candidates = proc.candidate_results || proc.memories || proc.extracted_memories || [];
      const storedCandidates = candidates.filter(c => c && (c.stored === true || (c.decision || '').toUpperCase() === 'LONG_TERM'));
      const isLongTermSaved = Boolean(proc.stored) || decision === 'LONG_TERM' || storedCandidates.length > 0;
      const recalledCount = Array.isArray(meta.memories_used) ? meta.memories_used.length : 0;

      if (isLongTermSaved || recalledCount > 0) {
        const note = document.createElement('div');
        note.className = 'chat-memory-note';

        const parts = [];
        if (isLongTermSaved) {
          const primaryCand = storedCandidates[0] || candidates[0];
          const candText = primaryCand ? (primaryCand.candidate_text || primaryCand.memory_text || primaryCand.content || '').trim() : '';
          const memType = ((primaryCand && primaryCand.memory_type) || proc.memory_type || '').toLowerCase();
          const typeLabel = memType && memType !== 'other' && memType !== 'temporary' ? `${memType}` : '';
          const preview = candText ? (candText.length > 64 ? candText.slice(0, 62) + '...' : candText) : '';

          parts.push(`
            <span class="mem-note-updated">
              <span class="mem-note-dot"></span>
              <span>Memory updated</span>
              ${typeLabel ? `<span class="mem-note-type">${escapeHtml(typeLabel)}</span>` : ''}
              ${preview ? `<span class="mem-note-detail">— ${escapeHtml(preview)}</span>` : ''}
            </span>
          `);
        }

        if (recalledCount > 0) {
          parts.push(`
            <span class="mem-note-recalled">
              Recalled ${recalledCount} ${recalledCount === 1 ? 'memory' : 'memories'}
            </span>
          `);
        }

        note.innerHTML = parts.join('<span class="mem-note-sep">·</span>');
        body.appendChild(note);
      }
    }

    if (meta && Array.isArray(meta.suggested_actions) && meta.suggested_actions.length > 0) {
      // Keep interactive pills only on the newest assistant reply
      thread.querySelectorAll('.chat-action-pills').forEach(el => el.remove());
      const pillsWrap = document.createElement('div');
      pillsWrap.className = 'chat-action-pills';
      for (const act of meta.suggested_actions.slice(0, 4)) {
        if (!act || !act.label) continue;
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'chat-action-pill';
        btn.textContent = act.label;
        btn.addEventListener('click', () => quickSend(act.prompt || act.label));
        pillsWrap.appendChild(btn);
      }
      if (pillsWrap.children.length > 0) {
        body.appendChild(pillsWrap);
      }
    }

    row.appendChild(av);
    row.appendChild(body);
    bubble.appendChild(row);
  } else {
    if (meta && Array.isArray(meta.attachments) && meta.attachments.length > 0) {
      const gal = document.createElement('div');
      gal.className = 'user-att-gallery';
      for (const att of meta.attachments.slice(0, 6)) {
        if (att.previewUrl) {
          const img = document.createElement('img');
          img.className = 'user-att-thumb';
          img.src = att.previewUrl;
          img.alt = att.relPath || 'image';
          gal.appendChild(img);
        } else {
          const pill = document.createElement('span');
          pill.className = 'user-att-pill';
          pill.textContent = (att.relPath || att.file?.name || 'file');
          gal.appendChild(pill);
        }
      }
      if (meta.attachments.length > 6) {
        const extra = document.createElement('span');
        extra.className = 'user-att-pill';
        extra.textContent = `+${meta.attachments.length - 6} more`;
        gal.appendChild(extra);
      }
      bubble.appendChild(gal);
    }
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
// Neural Knowledge Graph (White • Black • Navy Blue)
// ==========================================================================
let canvas, ctx;
let canvasWidth = 800, canvasHeight = 600;
let dragNode = null;
let dragOffsetX = 0, dragOffsetY = 0;
let pointerDownNode = null;
let pointerDownX = 0, pointerDownY = 0;
let pointerMoved = false;
let shiftOnPointerDown = false;
let selectedBubble = null;
let hoveredNode = null;
let isPanning = false;
let panStartX = 0, panStartY = 0;
let graphAlpha = 1.0;
let autoFitPending = false;

function getNodePalette(isLight) {
  if (isLight) {
    return {
      semantic:   { fill: '#FFFFFF', ring: '#05070C', core: '#05070C', text: '#05070C', code: 'SEM', glow: 'rgba(5, 7, 12, 0.16)' },
      episodic:   { fill: '#EFF6FF', ring: '#1D4ED8', core: '#1D4ED8', text: '#0A152E', code: 'EPI', glow: 'rgba(29, 78, 216, 0.18)' },
      procedural: { fill: '#F8FAFC', ring: '#0F1E3D', core: '#3B82F6', text: '#0F1E3D', code: 'PRO', glow: 'rgba(15, 30, 61, 0.15)' },
      temporary:  { fill: '#F1F5F9', ring: '#64748B', core: '#64748B', text: '#334155', code: 'TMP', glow: 'rgba(100, 116, 139, 0.14)' }
    };
  }
  return {
    semantic:   { fill: '#070B14', ring: '#FFFFFF', core: '#FFFFFF', text: '#FFFFFF', code: 'SEM', glow: 'rgba(255, 255, 255, 0.18)' },
    episodic:   { fill: '#09152E', ring: '#3B82F6', core: '#60A5FA', text: '#E2E8F0', code: 'EPI', glow: 'rgba(59, 130, 246, 0.25)' },
    procedural: { fill: '#0D1B38', ring: '#93C5FD', core: '#93C5FD', text: '#F8FAFC', code: 'PRO', glow: 'rgba(147, 197, 253, 0.22)' },
    temporary:  { fill: '#0B101B', ring: '#64748B', core: '#94A3B8', text: '#94A3B8', code: 'TMP', glow: 'rgba(100, 116, 139, 0.16)' }
  };
}

function hitTestGraphNode(mx, my) {
  for (let i = state.graphNodes.length - 1; i >= 0; i--) {
    const n = state.graphNodes[i];
    const hw = (n.w || 196) / 2;
    const hh = (n.h || 64) / 2;
    if (mx >= n.x - hw && mx <= n.x + hw && my >= n.y - hh && my <= n.y + hh) {
      return n;
    }
  }
  return null;
}

function initGraphSimulation() {
  canvas = document.getElementById('bubbleRopeCanvas');
  if (!canvas) return;
  ctx = canvas.getContext('2d');

  resizeCanvas();
  window.addEventListener('resize', resizeCanvas);

  canvas.addEventListener('mousedown', (e) => {
    const rect = canvas.getBoundingClientRect();
    const rawMx = e.clientX - rect.left;
    const rawMy = e.clientY - rect.top;

    const mx = (rawMx - state.graphPanX) / state.graphZoom;
    const my = (rawMy - state.graphPanY) / state.graphZoom;

    dragNode = hitTestGraphNode(mx, my);
    if (dragNode) {
      pointerDownNode = dragNode;
      pointerDownX = rawMx;
      pointerDownY = rawMy;
      pointerMoved = false;
      shiftOnPointerDown = Boolean(state.graphMultiSelect || e.shiftKey);

      dragNode.isDragging = true;
      dragOffsetX = mx - dragNode.x;
      dragOffsetY = my - dragNode.y;
      graphAlpha = Math.max(graphAlpha, 0.25);
    } else {
      pointerDownNode = null;
      pointerMoved = false;
      isPanning = true;
      panStartX = rawMx - state.graphPanX;
      panStartY = rawMy - state.graphPanY;
    }
  });

  canvas.addEventListener('mousemove', (e) => {
    const rect = canvas.getBoundingClientRect();
    const rawMx = e.clientX - rect.left;
    const rawMy = e.clientY - rect.top;
    const mx = (rawMx - state.graphPanX) / state.graphZoom;
    const my = (rawMy - state.graphPanY) / state.graphZoom;

    if (dragNode) {
      if (Math.hypot(rawMx - pointerDownX, rawMy - pointerDownY) > 5) {
        pointerMoved = true;
      }
      dragNode.x = mx - dragOffsetX;
      dragNode.y = my - dragOffsetY;
      dragNode.vx = 0;
      dragNode.vy = 0;
      dragNode.pinned = true;
      graphAlpha = Math.max(graphAlpha, 0.15);
      hideGraphTooltip();
      return;
    }

    if (isPanning) {
      state.graphPanX = rawMx - panStartX;
      state.graphPanY = rawMy - panStartY;
      hideGraphTooltip();
      return;
    }

    const hit = hitTestGraphNode(mx, my);
    hoveredNode = hit || null;
    canvas.style.cursor = hit ? 'pointer' : 'grab';
    if (hit) {
      showGraphTooltip(hit, rawMx, rawMy);
    } else {
      hideGraphTooltip();
    }
  });

  canvas.addEventListener('mouseleave', () => {
    hoveredNode = null;
    hideGraphTooltip();
  });

  window.addEventListener('mouseup', () => {
    if (pointerDownNode && !pointerMoved) {
      if (shiftOnPointerDown) {
        if (state.graphSelectedIds.has(pointerDownNode.id)) {
          state.graphSelectedIds.delete(pointerDownNode.id);
        } else {
          state.graphSelectedIds.add(pointerDownNode.id);
        }
        selectedBubble = pointerDownNode;
        updateGraphSelectionBar();
      } else {
        selectedBubble = pointerDownNode;
        showInspector(pointerDownNode);
      }
    }
    if (dragNode) {
      dragNode.isDragging = false;
      dragNode = null;
    }
    pointerDownNode = null;
    pointerMoved = false;
    shiftOnPointerDown = false;
    isPanning = false;
  });

  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.08 : 0.92;
    zoomGraph(factor);
  });

  canvas.addEventListener('dblclick', (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = (e.clientX - rect.left - state.graphPanX) / state.graphZoom;
    const my = (e.clientY - rect.top - state.graphPanY) / state.graphZoom;
    const hit = hitTestGraphNode(mx, my);
    if (hit) {
      selectedBubble = hit;
      showInspector(hit);
      openEditMemoryModal(hit.id);
    }
  });

  requestAnimationFrame(graphAnimationLoop);
}

function showGraphTooltip(node, x, y) {
  const tip = document.getElementById('graphTooltip');
  if (!tip) return;
  tip.innerHTML = `
    <div class="graph-tooltip-type">${escapeHtml(node.type.toUpperCase())}${node.category ? ` · ${escapeHtml(node.category.toUpperCase())}` : ''}</div>
    <div>${escapeHtml(node.fullLabel || node.label)}</div>
  `;
  const left = Math.min(canvasWidth - 295, Math.max(12, x + 16));
  const top = Math.min(canvasHeight - 90, Math.max(12, y - 10));
  tip.style.left = `${left}px`;
  tip.style.top = `${top}px`;
  tip.style.display = 'block';
}

function hideGraphTooltip() {
  const tip = document.getElementById('graphTooltip');
  if (tip) tip.style.display = 'none';
}

function filterGraphType(type) {
  state.graphTypeFilter = type;
  document.querySelectorAll('#graphLegend .legend-item').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.graphFilter === type);
  });
  updateGraphStatsBadge();
}

function getGraphSearchMatches(query = state.graphSearchQuery) {
  const q = (query || '').trim().toLowerCase();
  if (!q) return [];
  return (state.graphNodes || []).filter(n => {
    const haystack = `${n.fullLabel || ''} ${n.label || ''} ${n.category || ''} ${n.type || ''}`.toLowerCase();
    return haystack.includes(q);
  });
}

function updateGraphStatsBadge() {
  const badge = document.getElementById('graphStatsBadge');
  if (!badge) return;
  const total = state.graphNodes.length;
  const links = state.graphEdges.length;
  const q = (state.graphSearchQuery || '').trim();
  if (q) {
    const matches = getGraphSearchMatches(q);
    badge.textContent = `${matches.length} match${matches.length === 1 ? '' : 'es'} · ${total} nodes`;
    return;
  }
  const typeFilter = state.graphTypeFilter || 'all';
  if (typeFilter !== 'all') {
    const count = state.graphNodes.filter(n => n.type === typeFilter).length;
    badge.textContent = `${count} ${typeFilter} · ${total} total nodes`;
    return;
  }
  badge.textContent = `${total} nodes · ${links} links`;
}

function searchGraphNodes() {
  const input = document.getElementById('graphSearchInput');
  const clearBtn = document.getElementById('graphSearchClear');
  const resultsEl = document.getElementById('graphSearchResults');
  const query = (input?.value || '').trim();
  state.graphSearchQuery = query;

  if (clearBtn) {
    clearBtn.style.display = query ? 'inline-flex' : 'none';
  }
  updateGraphStatsBadge();

  if (!resultsEl) return;
  if (!query) {
    resultsEl.style.display = 'none';
    resultsEl.innerHTML = '';
    return;
  }

  const matches = getGraphSearchMatches(query);
  if (matches.length === 0) {
    resultsEl.innerHTML = '<div class="graph-search-empty">No matching memory bubbles</div>';
    resultsEl.style.display = 'flex';
    return;
  }

  resultsEl.innerHTML = matches.slice(0, 7).map(n => `
    <button type="button" class="graph-search-item" onclick="focusGraphNode('${escapeHtml(n.id)}')">
      <span class="graph-search-type">${escapeHtml(n.type.toUpperCase())}</span>
      <span class="graph-search-label">${escapeHtml(n.label)}</span>
    </button>
  `).join('');
  resultsEl.style.display = 'flex';
}

function handleGraphSearchKey(e) {
  if (e.key === 'Enter') {
    e.preventDefault();
    const matches = getGraphSearchMatches(state.graphSearchQuery);
    if (matches.length > 0) {
      focusGraphNode(matches[0].id);
    }
  } else if (e.key === 'Escape') {
    clearGraphSearch();
  }
}

function clearGraphSearch() {
  const input = document.getElementById('graphSearchInput');
  const clearBtn = document.getElementById('graphSearchClear');
  const resultsEl = document.getElementById('graphSearchResults');
  if (input) input.value = '';
  state.graphSearchQuery = '';
  if (clearBtn) clearBtn.style.display = 'none';
  if (resultsEl) {
    resultsEl.style.display = 'none';
    resultsEl.innerHTML = '';
  }
  updateGraphStatsBadge();
}

function focusGraphNode(nodeId) {
  const node = (state.graphNodes || []).find(n => String(n.id) === String(nodeId));
  if (!node) return;
  selectedBubble = node;
  showInspector(node);
  state.graphZoom = Math.max(1.0, Math.min(1.25, state.graphZoom || 1.05));
  state.graphPanX = (canvasWidth / 2) - node.x * state.graphZoom;
  state.graphPanY = (canvasHeight / 2) - node.y * state.graphZoom;
  const resultsEl = document.getElementById('graphSearchResults');
  if (resultsEl) resultsEl.style.display = 'none';
}

function zoomGraph(factor) {
  state.graphZoom = Math.max(0.4, Math.min(2.5, state.graphZoom * factor));
}

function resizeCanvas() {
  if (!canvas || !ctx) return;
  const parent = canvas.parentElement;
  if (!parent) return;
  const w = parent.clientWidth || window.innerWidth;
  const h = parent.clientHeight || window.innerHeight;
  if (w > 0 && h > 0) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvasWidth = w;
    canvasHeight = h;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
}

async function loadGraph() {
  try {
    const uid = encodeURIComponent(state.userId || 'default_user');
    const res = await fetch(`${API_BASE}/memory/graph?limit=100&user_id=${uid}`);
    if (res.ok) {
      const data = await res.json();
      buildBubbleNetwork(data.nodes || [], data.edges || []);
      return;
    }
  } catch (err) {}

  if (Array.isArray(state.allMemories) && state.allMemories.length > 0) {
    const fallbackNodes = state.allMemories.map(m => ({
      id: m.id,
      label: m.content || '',
      type: (m.memory_type || 'semantic').toLowerCase(),
      category: (m.category || '').toLowerCase(),
      importance: m.importance ?? 0.8,
      short_description: m.short_description || '',
      created_at: m.created_at || '',
      event_date: m.event_date || '',
      event_time: m.event_time || ''
    }));
    buildBubbleNetwork(fallbackNodes, []);
    return;
  }

  // Only show demo placeholders if there are genuinely zero memories loaded
  buildBubbleNetwork([], []);
}

function formatGraphConceptTitle(rawLabel, category = '', type = '') {
  const text = String(rawLabel || '').trim();
  if (!text) return 'Memory';
  const lower = text.toLowerCase();

  const nameMatch = text.match(/(?:user'?s?\s+name\s+is|my\s+name\s+is|call\s+me)\s+([A-Za-z]+)/i);
  if (nameMatch && nameMatch[1]) {
    const nm = nameMatch[1];
    return nm.charAt(0).toUpperCase() + nm.slice(1);
  }
  if (/\bgate\b/i.test(lower)) return 'GATE Exam';
  if (/\b(?:exam|test|quiz|midterm|final|viva)\b/i.test(lower)) return 'Exam';
  if (/\binterview\b/i.test(lower)) return 'Interview';

  return extractShortTopicWords(text, category ? extractShortTopicWords(category, 'Memory') : 'Memory');
}

function wrapCardLines(context, text, maxWidth, maxLines = 2) {
  const words = String(text || '').split(/\s+/).filter(Boolean);
  if (words.length === 0) return [''];
  const lines = [];
  let current = words[0];

  for (let i = 1; i < words.length; i++) {
    const next = `${current} ${words[i]}`;
    if (context.measureText(next).width <= maxWidth) {
      current = next;
    } else {
      lines.push(current);
      current = words[i];
      if (lines.length === maxLines - 1) {
        // Append remaining words and ellipsis if needed
        const rest = [current, ...words.slice(i + 1)].join(' ');
        let trimmed = rest;
        while (trimmed.length > 3 && context.measureText(trimmed + '…').width > maxWidth) {
          trimmed = trimmed.slice(0, -1);
        }
        lines.push(trimmed === rest ? rest : trimmed.trimEnd() + '…');
        return lines;
      }
    }
  }
  lines.push(current);
  return lines.slice(0, maxLines);
}

const SEMANTIC_DOMAIN_RULES = [
  {
    name: 'Anime & Media',
    re: /\b(?:anime|character|manga|naruto|sasuke|goku|luffy|gojo|sukuna|zoro|itachi|tanjiro|demon slayer|one piece|dragon ball|attack on titan|death note|jujutsu|movie|film|series|show|song|music|singer|band|actor|actress|game|gaming|marvel|dc|comic|cartoon|book|novel)\b/i
  },
  {
    name: 'Food & Dining',
    re: /\b(?:food|momos|momo|chicken|pizza|burger|pasta|biryani|coffee|tea|drink|cuisine|dish|eat|eating|snack|meal|restaurant|sweet|chocolate)\b/i
  },
  {
    name: 'Tech & Coding',
    re: /\b(?:python|fastapi|mongodb|javascript|typescript|react|node|code|coding|cooding|programming|developer|software|backend|frontend|api|database|sql|ai|ml|numpy|pandas|java|html|css|git|docker|linux)\b/i
  },
  {
    name: 'Study & Exams',
    re: /\b(?:exam|gate|study|studying|science|physics|chemistry|biology|photosynthesis|phtosynthesis|math|maths|subject|subjects|college|university|school|homework|assignment|quiz|test|midterm|viva|notes|syllabus)\b/i
  },
  {
    name: 'Identity & Profile',
    re: /\b(?:personal_identity|identity|name is|my name|call me|live in|lives in|nagpur|city|home|age|birthday|family|manthan)\b/i
  },
  {
    name: 'Schedule & Tasks',
    re: /\b(?:upcoming_event|tomorrow|tommorw|tomorow|today|tonight|interview|meeting|appointment|flight|trip|travel|deadline|reminder|checklist|docs)\b/i
  }
];

function classifySemanticDomain(node) {
  const explicitTopic = (node.raw && node.raw.topic) ? String(node.raw.topic) : '';
  if (explicitTopic) return explicitTopic;
  const blob = `${node.fullLabel || ''} ${node.label || ''} ${node.category || ''}`;
  for (const rule of SEMANTIC_DOMAIN_RULES) {
    if (rule.re.test(blob)) return rule.name;
  }
  return '';
}

function getSemanticStems(node) {
  const stop = new Set([
    'user', 'users', 'favorite', 'favourite', 'prefers', 'prefer', 'like', 'likes',
    'love', 'loves', 'have', 'having', 'want', 'wants', 'study', 'studying',
    'about', 'that', 'this', 'with', 'from', 'your', 'name', 'tomorrow', 'today', 'general'
  ]);
  let text = `${node.fullLabel || ''} ${node.label || ''}`.toLowerCase();
  for (const [wrong, right] of Object.entries(TOPIC_TYPO_MAP)) {
    text = text.replace(new RegExp(`\\b${wrong}\\b`, 'gi'), right);
  }
  const words = text.match(/[a-z0-9]+/g) || [];
  const stems = new Set();
  for (const w of words) {
    if (w.length >= 4 && !stop.has(w)) {
      stems.add(w.length > 5 ? w.slice(0, 5) : w);
    }
  }
  return stems;
}

function clipRayToRectEdge(x1, y1, w, h, tx, ty) {
  const dx = tx - x1;
  const dy = ty - y1;
  if (Math.abs(dx) < 0.001 && Math.abs(dy) < 0.001) return { x: x1, y: y1 };
  const hw = (w || 196) / 2;
  const hh = (h || 64) / 2;
  const scaleX = Math.abs(dx) > 0.001 ? hw / Math.abs(dx) : Infinity;
  const scaleY = Math.abs(dy) > 0.001 ? hh / Math.abs(dy) : Infinity;
  const t = Math.min(scaleX, scaleY);
  return { x: x1 + dx * t, y: y1 + dy * t };
}

function stepGraphPhysics(nodes, edges, alpha = 0.4) {
  if (!Array.isArray(nodes) || nodes.length === 0) return;
  const cx = canvasWidth / 2 || 480;
  const cy = canvasHeight / 2 || 320;
  const idMap = {};
  nodes.forEach(n => { idMap[n.id] = n; });

  const linkedPairs = new Set();
  for (const e of edges || []) {
    const s = idMap[e.source];
    const t = idMap[e.target];
    if (!s || !t || s === t) continue;
    const key = s.id < t.id ? `${s.id}::${t.id}` : `${t.id}::${s.id}`;
    linkedPairs.add(key);

    const dx = t.x - s.x;
    const dy = t.y - s.y;
    const dist = Math.hypot(dx, dy) || 0.01;
    const restLen = e.restLength || 255;
    const pull = ((dist - restLen) / dist) * 0.14 * alpha;
    const fx = dx * pull;
    const fy = dy * pull;

    if (!s.isDragging && !s.pinned) { s.vx += fx; s.vy += fy; }
    if (!t.isDragging && !t.pinned) { t.vx -= fx; t.vy -= fy; }
  }

  // Pairwise card repulsion: keeps linked cards clearly separated & drifts unrelated topics apart
  for (let i = 0; i < nodes.length; i++) {
    const a = nodes[i];
    for (let j = i + 1; j < nodes.length; j++) {
      const b = nodes[j];
      let dx = b.x - a.x;
      let dy = b.y - a.y;
      if (Math.abs(dx) < 0.01 && Math.abs(dy) < 0.01) {
        dx = (i % 2 === 0 ? 1 : -1) * 2;
        dy = (j % 2 === 0 ? 1 : -1) * 2;
      }
      const dist = Math.hypot(dx, dy) || 0.01;
      const key = a.id < b.id ? `${a.id}::${b.id}` : `${b.id}::${a.id}`;
      const isLinked = linkedPairs.has(key);

      const minX = (a.w + b.w) * 0.5 + (isLinked ? 34 : 74);
      const minY = (a.h + b.h) * 0.5 + (isLinked ? 30 : 62);
      const normD = Math.hypot(dx / minX, dy / minY);
      if (normD < 1.0) {
        const push = (1.0 - normD) * 14 * alpha;
        const ux = dx / dist;
        const uy = dy / dist;
        if (!a.isDragging && !a.pinned) { a.vx -= ux * push; a.vy -= uy * push; }
        if (!b.isDragging && !b.pinned) { b.vx += ux * push; b.vy += uy * push; }
      } else if (!isLinked && dist < 390) {
        const rep = ((390 - dist) / 390) * 2.2 * alpha;
        const ux = dx / dist;
        const uy = dy / dist;
        if (!a.isDragging && !a.pinned) { a.vx -= ux * rep; a.vy -= uy * rep; }
        if (!b.isDragging && !b.pinned) { b.vx += ux * rep; b.vy += uy * rep; }
      }
    }
  }

  for (const n of nodes) {
    if (n.isDragging || n.pinned) {
      n.vx = 0;
      n.vy = 0;
      continue;
    }
    n.vx += (cx - n.x) * 0.007 * alpha;
    n.vy += (cy - n.y) * 0.007 * alpha;
    n.vx *= 0.78;
    n.vy *= 0.78;
    n.x += n.vx;
    n.y += n.vy;
  }
}

function computeOrganizedGraphLayout(nodes, edges = state.graphEdges) {
  state.graphClusterHeaders = [];
  if (!Array.isArray(nodes) || nodes.length === 0) return;

  const parent = nodes.map((_, i) => i);
  const find = (i) => {
    while (parent[i] !== i) {
      parent[i] = parent[parent[i]];
      i = parent[i];
    }
    return i;
  };
  const unite = (a, b) => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent[rb] = ra;
  };

  const idToIdx = {};
  const domains = nodes.map(classifySemanticDomain);
  nodes.forEach((n, idx) => {
    n.semanticDomain = domains[idx];
    idToIdx[n.id] = idx;
  });

  for (const e of edges || []) {
    const si = idToIdx[String(e.source)];
    const ti = idToIdx[String(e.target)];
    if (si !== undefined && ti !== undefined) unite(si, ti);
  }

  const compMap = {};
  nodes.forEach((n, idx) => {
    const r = find(idx);
    if (!compMap[r]) compMap[r] = [];
    compMap[r].push(n);
  });

  const components = Object.values(compMap).sort((a, b) => b.length - a.length);
  const cx = canvasWidth / 2 || 480;
  const cy = canvasHeight / 2 || 320;
  const goldenAngle = 2.399963229728653;

  components.forEach((comp, cIdx) => {
    const baseDist = components.length === 1 ? 0 : 150 + Math.sqrt(cIdx) * 145;
    const baseAng = cIdx * goldenAngle;
    const compX = cx + Math.cos(baseAng) * baseDist;
    const compY = cy + Math.sin(baseAng) * baseDist * 0.85;

    comp.forEach((node, nIdx) => {
      if (node.pinned) return;
      const localAng = nIdx * 1.45;
      const localR = comp.length === 1 ? 0 : 90 + nIdx * 45;
      node.x = compX + Math.cos(localAng) * localR;
      node.y = compY + Math.sin(localAng) * localR;
      node.vx = 0;
      node.vy = 0;
    });
  });

  for (let step = 0; step < 95; step++) {
    const a = Math.max(0.12, 1.0 - step / 95);
    stepGraphPhysics(nodes, edges, a);
  }
}

function buildBubbleNetwork(rawNodes, rawEdges) {
  const cx = canvasWidth / 2 || 460;
  const cy = canvasHeight / 2 || 320;

  const degreeMap = {};
  for (const e of rawEdges) {
    const s = String(e.source);
    const t = String(e.target);
    degreeMap[s] = (degreeMap[s] || 0) + 1;
    degreeMap[t] = (degreeMap[t] || 0) + 1;
  }

  state.graphNodes = rawNodes.map((n, i) => {
    const id = String(n.id || i);
    const typeKey = (n.type || 'semantic').toLowerCase();
    const category = (n.category || '').toLowerCase();
    const fullLabel = n.label || n.content || `Memory ${i + 1}`;
    const shortTitle = formatGraphConceptTitle(fullLabel, category, typeKey);

    return {
      id,
      label: shortTitle,
      fullLabel,
      category,
      topic: n.topic || '',
      importance: n.importance ?? 0.8,
      short_description: n.short_description || '',
      created_at: n.created_at || '',
      event_date: n.event_date || '',
      event_time: n.event_time || '',
      set_ago_label: n.set_ago_label || '',
      time_left_label: n.time_left_label || '',
      type: typeKey,
      x: cx,
      y: cy,
      targetX: cx,
      targetY: cy,
      vx: 0,
      vy: 0,
      w: 196,
      h: 64,
      radius: 32,
      degree: degreeMap[id] || 0,
      isDragging: false,
      pinned: false,
      raw: n
    };
  });

  state.graphEdges = rawEdges.map(e => ({
    source: String(e.source),
    target: String(e.target),
    relationship: e.relationship || 'similar',
    strength: e.strength || (e.relationship === 'profile' ? 'hub' : 'strong'),
    restLength: (e.strength === 'hub' || e.relationship === 'profile') ? 355 : 268
  }));

  const existingPair = new Set(
    state.graphEdges.map(e => [e.source, e.target].sort().join('::'))
  );
  const domains = state.graphNodes.map(classifySemanticDomain);
  const stems = state.graphNodes.map(getSemanticStems);

  for (let i = 0; i < state.graphNodes.length; i++) {
    for (let j = i + 1; j < state.graphNodes.length; j++) {
      const a = state.graphNodes[i];
      const b = state.graphNodes[j];
      const pairKey = [a.id, b.id].sort().join('::');
      if (existingPair.has(pairKey)) continue;
      let rel = null;
      if (domains[i] && domains[i] === domains[j]) {
        rel = domains[i].toLowerCase().replace(/\s*&\s*/g, '_');
      } else {
        for (const s of stems[i]) {
          if (stems[j].has(s)) {
            rel = s;
            break;
          }
        }
      }
      if (rel) {
        existingPair.add(pairKey);
        state.graphEdges.push({
          source: a.id,
          target: b.id,
          relationship: rel,
          strength: 'strong',
          restLength: 268
        });
      }
    }
  }

  // Fallback hub spoke links in frontend if backend didn't emit them
  const hubIdx = state.graphNodes.findIndex(
    (n, idx) => domains[idx] === 'Identity & Profile' || ['personal_identity', 'identity', 'name'].includes(n.category)
  );
  if (hubIdx >= 0 && state.graphNodes.length > 1) {
    const hub = state.graphNodes[hubIdx];
    const coveredDomains = new Set();
    state.graphNodes.forEach((n, idx) => {
      if (idx === hubIdx) return;
      const dom = domains[idx] || n.category || n.id;
      const pairKey = [hub.id, n.id].sort().join('::');
      if (!coveredDomains.has(dom)) {
        coveredDomains.add(dom);
        if (!existingPair.has(pairKey)) {
          existingPair.add(pairKey);
          state.graphEdges.push({
            source: hub.id,
            target: n.id,
            relationship: 'profile',
            strength: 'hub',
            restLength: 355
          });
        }
      }
    });
  }

  computeOrganizedGraphLayout(state.graphNodes, state.graphEdges);
  updateGraphStatsBadge();
  graphAlpha = 0.35;
  autoFitPending = true;
}

// HiDPI Architectural Node Graph + Direct Associative Links (Linxicon Topology + MASH Studio Cards)
function graphAnimationLoop() {
  if (ctx && canvasWidth && canvasHeight) {
    const isLight = document.body.classList.contains('high-contrast-studio');
    const palette = getNodePalette(isLight);

    ctx.clearRect(0, 0, canvasWidth, canvasHeight);

    // Subtle crisp architectural dot grid
    ctx.save();
    ctx.fillStyle = isLight ? 'rgba(15, 23, 42, 0.06)' : 'rgba(148, 163, 184, 0.08)';
    const gridGap = 28;
    for (let gx = (state.graphPanX % gridGap); gx < canvasWidth; gx += gridGap) {
      for (let gy = (state.graphPanY % gridGap); gy < canvasHeight; gy += gridGap) {
        ctx.fillRect(gx, gy, 1, 1);
      }
    }
    ctx.restore();

    ctx.save();
    ctx.translate(state.graphPanX, state.graphPanY);
    ctx.scale(state.graphZoom, state.graphZoom);

    const activeNode = hoveredNode || selectedBubble;
    const connectedIds = new Set();
    if (activeNode) {
      connectedIds.add(activeNode.id);
      for (const e of state.graphEdges) {
        if (e.source === activeNode.id) connectedIds.add(e.target);
        if (e.target === activeNode.id) connectedIds.add(e.source);
      }
    }

    // Smooth organic force settling (similar concepts stay close, unrelated stay separated)
    if (graphAlpha > 0.005 || dragNode !== null) {
      stepGraphPhysics(state.graphNodes, state.graphEdges, dragNode ? 0.42 : Math.max(0.08, graphAlpha));
      if (!dragNode) {
        graphAlpha *= 0.9;
        if (autoFitPending && graphAlpha < 0.16) {
          centerGraphView();
          autoFitPending = false;
        }
      }
    }

    const typeFilter = state.graphTypeFilter || 'all';
    const searchQ = (state.graphSearchQuery || '').trim().toLowerCase();
    const searchMatchSet = searchQ
      ? new Set(getGraphSearchMatches(searchQ).map(n => n.id))
      : null;

    const nodeMatchesFilter = (n) => {
      const matchType = typeFilter === 'all' || n.type === typeFilter;
      const matchSearch = !searchMatchSet || searchMatchSet.has(n.id);
      return matchType && matchSearch;
    };

    // 4. Clean 360-degree Straight Perimeter Links (Linxicon Topology)
    for (const edge of state.graphEdges) {
      const s = state.graphNodes.find(n => n.id === edge.source);
      const t = state.graphNodes.find(n => n.id === edge.target);
      if (!s || !t) continue;

      const isActiveEdge = activeNode && (edge.source === activeNode.id || edge.target === activeNode.id);
      const filterVisible = nodeMatchesFilter(s) && nodeMatchesFilter(t);
      const isDimmed = (activeNode && !isActiveEdge) || !filterVisible;

      const pStart = clipRayToRectEdge(s.x, s.y, s.w, s.h, t.x, t.y);
      const pEnd = clipRayToRectEdge(t.x, t.y, t.w, t.h, s.x, s.y);

      ctx.save();
      ctx.globalAlpha = isDimmed ? 0.14 : (isActiveEdge ? 0.98 : (edge.strength === 'hub' ? 0.65 : 0.85));

      ctx.beginPath();
      if (edge.strength === 'hub' && !isActiveEdge) {
        ctx.setLineDash([5, 5]);
      }
      ctx.moveTo(pStart.x, pStart.y);
      ctx.lineTo(pEnd.x, pEnd.y);
      ctx.strokeStyle = isActiveEdge
        ? (isLight ? '#1D4ED8' : '#FFFFFF')
        : (isLight ? '#64748B' : '#7C93B8');
      ctx.lineWidth = isActiveEdge ? 2.2 : (edge.strength === 'hub' ? 1.3 : 1.7);
      ctx.stroke();
      ctx.setLineDash([]);

      // Tiny clean connector port dots
      [ [pStart.x, pStart.y], [pEnd.x, pEnd.y] ].forEach(([px, py]) => {
        ctx.beginPath();
        ctx.arc(px, py, isActiveEdge ? 3.4 : 2.8, 0, Math.PI * 2);
        ctx.fillStyle = isActiveEdge ? (isLight ? '#1D4ED8' : '#FFFFFF') : (isLight ? '#475569' : '#93C5FD');
        ctx.fill();
      });

      // Relationship badge only on hover/selection
      if (isActiveEdge && edge.relationship && edge.relationship !== 'rope_tie') {
        const mx = (pStart.x + pEnd.x) / 2;
        const my = (pStart.y + pEnd.y) / 2;
        const cleanRel = String(edge.relationship).replace(/_/g, ' ');
        ctx.font = '500 10px "JetBrains Mono", monospace';
        const rw = ctx.measureText(cleanRel).width;
        ctx.fillStyle = isLight ? '#0A152E' : '#0D121F';
        ctx.beginPath();
        ctx.roundRect(mx - rw / 2 - 6, my - 9, rw + 12, 18, 5);
        ctx.fill();
        ctx.strokeStyle = isLight ? '#1D4ED8' : 'rgba(255, 255, 255, 0.22)';
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.fillStyle = '#FFFFFF';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(cleanRel, mx, my);
      }

      ctx.restore();
    }

    // 5. Sleek Architectural Node Cards (Restored Professional Studio Cards)
    for (const node of state.graphNodes) {
      const style = palette[node.type] || palette.semantic;
      const isSel = (selectedBubble && selectedBubble.id === node.id) || state.graphSelectedIds.has(node.id);
      const isMultiHit = state.graphSelectedIds.has(node.id);
      const isHov = hoveredNode && hoveredNode.id === node.id;
      const isSearchHit = Boolean(searchMatchSet && searchMatchSet.has(node.id));
      const isConnected = connectedIds.has(node.id);
      const filterVisible = nodeMatchesFilter(node);
      const isDimmed = (activeNode && !isConnected && state.graphSelectedIds.size === 0) || !filterVisible;

      const x0 = node.x - node.w / 2;
      const y0 = node.y - node.h / 2;

      ctx.save();
      if (isDimmed) ctx.globalAlpha = 0.18;

      // Soft elevation shadow
      ctx.shadowColor = isLight ? 'rgba(15, 23, 42, 0.08)' : 'rgba(0, 0, 0, 0.45)';
      ctx.shadowBlur = isSel || isHov || isSearchHit ? 18 : 10;
      ctx.shadowOffsetY = 4;

      // Card surface
      ctx.fillStyle = isLight ? '#FFFFFF' : '#0D121F';
      ctx.beginPath();
      ctx.roundRect(x0, y0, node.w, node.h, 9);
      ctx.fill();

      ctx.shadowBlur = 0;
      ctx.shadowOffsetY = 0;

      // Card border
      ctx.strokeStyle = (isMultiHit || isSel || isHov || isSearchHit)
        ? (isMultiHit ? '#3B82F6' : (isLight ? '#1D4ED8' : (isSearchHit ? '#60A5FA' : '#FFFFFF')))
        : (isLight ? 'rgba(15, 23, 42, 0.14)' : 'rgba(255, 255, 255, 0.12)');
      ctx.lineWidth = (isMultiHit || isSel || isHov || isSearchHit) ? 2 : 1;
      ctx.stroke();

      if (isMultiHit) {
        ctx.fillStyle = '#2563EB';
        ctx.beginPath();
        ctx.arc(x0 + node.w - 11, y0 + 11, 6, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(x0 + node.w - 14, y0 + 11);
        ctx.lineTo(x0 + node.w - 11.5, y0 + 13.5);
        ctx.lineTo(x0 + node.w - 7.5, y0 + 8.5);
        ctx.stroke();
      }

      // Left type accent stripe
      ctx.fillStyle = style.ring;
      ctx.beginPath();
      ctx.roundRect(x0 + 1, y0 + 10, 3, node.h - 20, 2);
      ctx.fill();

      // Header row inside card: type (+ category if meaningful)
      const catTag = node.category && node.category !== 'general' ? ` · ${node.category.replace(/_/g, ' ').toUpperCase()}` : '';
      ctx.font = '600 9px "JetBrains Mono", monospace';
      ctx.fillStyle = isLight ? '#64748B' : '#94A3B8';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(`${node.type.toUpperCase()}${catTag}`.slice(0, 26), x0 + 13, y0 + 9);

      // Clean 2-line word-wrapped concept title
      ctx.font = '500 12px "Inter", sans-serif';
      ctx.fillStyle = isLight ? '#090D16' : '#F8FAFC';
      const lines = wrapCardLines(ctx, node.label, node.w - 24, 2);
      lines.forEach((line, idx) => {
        ctx.fillText(line, x0 + 13, y0 + 25 + idx * 15);
      });

      ctx.restore();
    }

    ctx.restore();
  }

  requestAnimationFrame(graphAnimationLoop);
}

function centerGraphView() {
  if (!state.graphNodes.length) {
    state.graphZoom = 1;
    state.graphPanX = 0;
    state.graphPanY = 0;
    return;
  }
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const n of state.graphNodes) {
    minX = Math.min(minX, n.x - n.w / 2);
    maxX = Math.max(maxX, n.x + n.w / 2);
    minY = Math.min(minY, n.y - n.h / 2);
    maxY = Math.max(maxY, n.y + n.h / 2);
  }
  const gw = Math.max(1, maxX - minX);
  const gh = Math.max(1, maxY - minY);
  const pad = 120;
  const zoomX = (canvasWidth - pad) / gw;
  const zoomY = (canvasHeight - pad) / gh;
  state.graphZoom = Math.max(0.55, Math.min(1.15, Math.min(zoomX, zoomY)));
  const midX = (minX + maxX) / 2;
  const midY = (minY + maxY) / 2;
  state.graphPanX = canvasWidth / 2 - midX * state.graphZoom;
  state.graphPanY = canvasHeight / 2 - midY * state.graphZoom;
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
  const btn = document.getElementById('btnGraphDrift');
  if (btn) btn.classList.toggle('active', state.floatActive);
}

function resetGraphView() {
  state.graphNodes.forEach(n => {
    n.pinned = false;
    n.vx = 0;
    n.vy = 0;
  });
  computeOrganizedGraphLayout(state.graphNodes);
  graphAlpha = 0.6;
  autoFitPending = true;
  centerGraphView();
}

function buildLocalNodeDescription(node) {
  const full = String(node.fullLabel || node.label || '').trim();
  const topic = String(node.topic || classifySemanticDomain(node) || node.category || 'General').replace(/_/g, ' ');
  const connected = (state.graphEdges || []).filter(e => e.source === node.id || e.target === node.id).length;
  if (!full) return `Stored ${node.type || 'memory'} node under ${topic}.`;
  const base = /[.!?]$/.test(full) ? full : `${full}.`;
  return `${base} Organized under ${topic} (${connected} connected link${connected === 1 ? '' : 's'}).`;
}

async function fetchAndRenderNodeDescription(node) {
  const descEl = document.getElementById('detailDescription');
  const timelineEl = document.getElementById('detailTimeline');
  if (!descEl || !node) return;

  const memFromVault = (state.allMemories || []).find(m => String(m.id) === String(node.id));
  const localSpan = getItemTimelineSpan({ ...memFromVault, ...node });
  if (timelineEl) {
    if (localSpan.combined) {
      timelineEl.textContent = localSpan.combined;
      timelineEl.style.display = 'block';
    } else {
      timelineEl.style.display = 'none';
    }
  }

  const cached = (node.short_description || memFromVault?.short_description || '').trim();
  if (cached) {
    node.short_description = cached;
    descEl.textContent = cached;
    return;
  }

  descEl.textContent = 'Generating short description...';
  const targetId = String(node.id);
  try {
    const res = await fetch(`${API_BASE}/memories/${encodeURIComponent(targetId)}/describe`);
    if (res.ok) {
      const data = await res.json();
      const desc = (data.description || '').trim();
      if (data.set_ago_label) node.set_ago_label = data.set_ago_label;
      if (data.time_left_label !== undefined) node.time_left_label = data.time_left_label;

      if (selectedBubble && String(selectedBubble.id) === targetId) {
        const refreshedSpan = getItemTimelineSpan({ ...memFromVault, ...node });
        const liveTimeline = document.getElementById('detailTimeline');
        if (liveTimeline && refreshedSpan.combined) {
          liveTimeline.textContent = refreshedSpan.combined;
          liveTimeline.style.display = 'block';
        }
        if (desc) {
          node.short_description = desc;
          if (memFromVault) memFromVault.short_description = desc;
          const liveDescEl = document.getElementById('detailDescription');
          if (liveDescEl) liveDescEl.textContent = desc;
        }
      }
      if (desc) return;
    }
  } catch (err) {}

  if (selectedBubble && String(selectedBubble.id) === targetId) {
    descEl.textContent = buildLocalNodeDescription(node);
  }
}

function showInspector(node) {
  const card = document.getElementById('bubbleDetailSheet') || document.getElementById('bubbleInspector');
  if (!card) return;
  const typeEl = document.getElementById('detailType') || document.getElementById('inspectorType');
  const titleEl = document.getElementById('detailTitle');
  const textEl = document.getElementById('detailContent') || document.getElementById('inspectorText');
  const metaEl = document.getElementById('detailMeta') || document.getElementById('inspectorMeta');
  const editBtn = document.getElementById('detailEditBtn');
  const delBtn = document.getElementById('detailDeleteBtn');

  const topicLabel = node.topic || classifySemanticDomain(node) || '';
  if (typeEl) {
    typeEl.textContent = topicLabel
      ? `${topicLabel.toUpperCase()} · ${node.type.toUpperCase()}`
      : `${node.type.toUpperCase()} NODE`;
  }
  if (titleEl) titleEl.textContent = node.label || 'Memory';
  if (textEl) textEl.textContent = node.fullLabel || node.label;

  const connected = state.graphEdges.filter(e => e.source === node.id || e.target === node.id).length;
  const catText = node.category ? node.category : 'general';
  if (metaEl) metaEl.textContent = `Category: ${catText}  •  Links: ${connected}  •  Type: ${node.type.toUpperCase()}`;

  if (editBtn) {
    editBtn.onclick = () => openEditMemoryModal(node.id);
  }
  if (delBtn) {
    delBtn.onclick = () => {
      closeInspector();
      deleteMemory(node.id);
    };
  }
  card.style.display = 'block';
  fetchAndRenderNodeDescription(node);
}

function closeInspector() {
  const card = document.getElementById('bubbleDetailSheet') || document.getElementById('bubbleInspector');
  if (card) card.style.display = 'none';
  selectedBubble = null;
}

function toggleGraphMultiSelect() {
  state.graphMultiSelect = !state.graphMultiSelect;
  const btn = document.getElementById('btnGraphMultiSelect');
  if (btn) btn.classList.toggle('active', state.graphMultiSelect);
  if (state.graphMultiSelect && selectedBubble && selectedBubble.id) {
    state.graphSelectedIds.add(selectedBubble.id);
  }
  updateGraphSelectionBar();
}

function updateGraphSelectionBar() {
  const bar = document.getElementById('graphSelectionBar');
  const countEl = document.getElementById('graphSelectionCount');
  const delBtn = document.getElementById('btnGraphDeleteSelected');
  if (!bar) return;

  const count = state.graphSelectedIds.size;
  if (count === 0 && !state.graphMultiSelect) {
    bar.style.display = 'none';
    return;
  }
  bar.style.display = 'flex';
  if (countEl) countEl.textContent = `${count} selected`;
  if (delBtn) delBtn.disabled = count === 0;
}

function selectConnectedString() {
  const seeds = [];
  if (selectedBubble && selectedBubble.id) seeds.push(String(selectedBubble.id));
  for (const id of state.graphSelectedIds) {
    if (!seeds.includes(String(id))) seeds.push(String(id));
  }
  if (seeds.length === 0) return;

  const visited = new Set(seeds);
  const queue = [...seeds];
  while (queue.length > 0) {
    const cur = queue.shift();
    for (const edge of state.graphEdges || []) {
      const s = String(edge.source);
      const t = String(edge.target);
      if (s === cur && !visited.has(t)) {
        visited.add(t);
        queue.push(t);
      } else if (t === cur && !visited.has(s)) {
        visited.add(s);
        queue.push(s);
      }
    }
  }

  for (const id of visited) {
    state.graphSelectedIds.add(id);
  }
  updateGraphSelectionBar();
}

function clearGraphSelection() {
  state.graphSelectedIds.clear();
  state.graphMultiSelect = false;
  const btn = document.getElementById('btnGraphMultiSelect');
  if (btn) btn.classList.remove('active');
  updateGraphSelectionBar();
}

async function deleteSelectedBubbles() {
  const ids = [...state.graphSelectedIds];
  if (ids.length === 0) return;
  const label = ids.length === 1 ? '1 selected memory bubble' : `${ids.length} selected memory bubbles`;
  if (!confirm(`Delete ${label}? This cannot be undone.`)) return;

  try {
    await fetch(`${API_BASE}/memories/bulk-delete`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ids })
    });
  } catch (err) {}

  const idSet = new Set(ids);
  state.allMemories = state.allMemories.filter(m => !idSet.has(m.id));
  clearGraphSelection();
  closeInspector();
  renderVault();
  loadGraph();
  loadTelemetry();
  loadAssistantBriefing();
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
    const uid = encodeURIComponent(state.userId || 'default_user');
    const [resMain, resTemp] = await Promise.all([
      fetch(`${API_BASE}/memories?limit=150&user_id=${uid}`),
      fetch(`${API_BASE}/memories?type=temporary&limit=50&user_id=${uid}`).catch(() => null)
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
      applyUserProfileUI();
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
    grid.innerHTML = '<div class="loading-state">No memories match the current filter criteria.</div>';
    return;
  }

  grid.innerHTML = list.map(m => {
    const rawScore = Number(m.relevance ?? m.final_score ?? 0.85);
    const score = Number.isNaN(rawScore) ? 0.85 : rawScore;
    const pct = Math.max(0, Math.min(100, Math.round(score * 100)));
    const memType = (m.memory_type || 'semantic').toLowerCase();
    return `
      <div class="mem-card">
        <div class="mem-card-header">
          <span class="mem-tag ${escapeHtml(memType)}">${escapeHtml(memType)}</span>
          <span class="mem-card-date">${m.created_at ? new Date(m.created_at).toLocaleDateString() : 'Active'}</span>
        </div>
        <p class="mem-card-body">${escapeHtml(m.content || '')}</p>
        <div class="mem-card-footer">
          <div class="mem-score-pill">
            <span>Score ${score.toFixed(2)}</span>
            <span class="mem-score-meter"><span class="mem-score-fill" style="width:${pct}%"></span></span>
          </div>
          <div class="mem-card-actions">
            <button class="mem-edit-btn" onclick="openEditMemoryModal('${escapeHtml(m.id)}')">Edit</button>
            <button class="mem-delete-btn" onclick="deleteMemory('${escapeHtml(m.id)}')">Delete</button>
          </div>
        </div>
      </div>
    `;
  }).join('');
}

async function openEditMemoryModal(memoryId) {
  const modal = document.getElementById('editMemoryModal');
  if (!modal) return;

  const idStr = String(memoryId || '');
  let mem = (state.allMemories || []).find(m => String(m.id) === idStr);
  const node = (state.graphNodes || []).find(n => String(n.id) === idStr);

  if (!mem && !node) {
    try {
      const res = await fetch(`${API_BASE}/memories/${encodeURIComponent(idStr)}`);
      if (res.ok) mem = await res.json();
    } catch (err) {}
  }

  const contentVal = mem?.content || node?.fullLabel || node?.label || '';
  const typeVal = (mem?.memory_type || node?.type || 'SEMANTIC').toUpperCase();
  const catVal = mem?.category || node?.category || 'general';
  const rawImp = Number(mem?.importance ?? node?.importance ?? 0.8);
  const impVal = Number.isNaN(rawImp) ? 0.8 : Math.max(0, Math.min(1, rawImp));

  document.getElementById('editMemId').value = idStr;
  document.getElementById('editMemContent').value = contentVal;
  const typeSelect = document.getElementById('editMemType');
  if (typeSelect) {
    typeSelect.value = ['SEMANTIC', 'EPISODIC', 'PROCEDURAL', 'TEMPORARY'].includes(typeVal) ? typeVal : 'SEMANTIC';
  }
  document.getElementById('editMemCategory').value = catVal;
  const impEl = document.getElementById('editMemImportance');
  const impDisp = document.getElementById('editMemImpVal');
  if (impEl) impEl.value = impVal.toFixed(2);
  if (impDisp) impDisp.textContent = impVal.toFixed(2);

  modal.classList.add('open');
  setTimeout(() => document.getElementById('editMemContent')?.focus(), 40);
}

async function handleEditMemorySubmit(e) {
  e.preventDefault();
  const id = (document.getElementById('editMemId')?.value || '').trim();
  const memoryText = (document.getElementById('editMemContent')?.value || '').trim();
  const memoryType = (document.getElementById('editMemType')?.value || 'SEMANTIC').toUpperCase();
  const category = (document.getElementById('editMemCategory')?.value || 'general').trim() || 'general';
  const impScore = parseFloat(document.getElementById('editMemImportance')?.value ?? '0.80');
  if (!id || !memoryText) return;

  const saveBtn = document.getElementById('editMemSaveBtn');
  if (saveBtn) {
    saveBtn.disabled = true;
    saveBtn.textContent = 'Saving...';
  }

  let updatedView = null;
  try {
    const res = await fetch(`${API_BASE}/memories/${encodeURIComponent(id)}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        memory_text: memoryText,
        memory_type: memoryType,
        category,
        importance_score: Number.isNaN(impScore) ? 0.8 : impScore,
      })
    });
    if (res.ok) {
      updatedView = await res.json();
    }
  } catch (err) {}

  if (saveBtn) {
    saveBtn.disabled = false;
    saveBtn.textContent = 'Save Changes';
  }

  const idx = (state.allMemories || []).findIndex(m => String(m.id) === id);
  if (updatedView) {
    if (idx >= 0) state.allMemories[idx] = updatedView;
    else state.allMemories.unshift(updatedView);
  } else if (idx >= 0) {
    state.allMemories[idx] = {
      ...state.allMemories[idx],
      content: memoryText,
      memory_type: memoryType.toLowerCase(),
      category: category.toLowerCase(),
      importance: impScore,
      short_description: ''
    };
  }

  closeModal('editMemoryModal');
  renderVault();
  await loadGraph();
  loadTelemetry();
  loadAssistantBriefing();

  if (selectedBubble && String(selectedBubble.id) === id) {
    const refreshedNode = (state.graphNodes || []).find(n => String(n.id) === id);
    if (refreshedNode) {
      selectedBubble = refreshedNode;
      showInspector(refreshedNode);
    }
  }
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
    user_id: state.userId || 'default_user',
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
    const uid = encodeURIComponent(state.userId || 'default_user');
    const [analyticsRes, logsRes] = await Promise.all([
      fetch(`${API_BASE}/analytics?user_id=${uid}`),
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
      renderTelemetryCharts();
      renderTelemetryLogs();
      return;
    }
  } catch (err) {}

  if (totalEl) totalEl.textContent = state.allMemories.length;
  if (impEl) impEl.textContent = avg(memImps);
  if (relEl) relEl.textContent = avg(memRels);
  if (useEl) useEl.textContent = avg(memUses);
  renderTelemetryCharts();
  renderTelemetryLogs();
}

function renderTelemetryCharts() {
  const counts = { semantic: 0, episodic: 0, procedural: 0, temporary: 0 };
  let longTermCount = 0;
  let tempRetentionCount = 0;

  for (const m of state.allMemories) {
    const t = (m.memory_type || 'temporary').toLowerCase();
    if (counts[t] !== undefined) counts[t] += 1;
    else counts.temporary += 1;

    if (m.is_longterm === false || t === 'temporary' || m.retention_status === 'temporary') {
      tempRetentionCount += 1;
    } else {
      longTermCount += 1;
    }
  }

  const total = Math.max(1, state.allMemories.length);
  const typeTotalEl = document.getElementById('chartTypeTotal');
  if (typeTotalEl) typeTotalEl.textContent = `${state.allMemories.length} records`;

  const typeBar = document.getElementById('telemetryTypeBar');
  const typeLegend = document.getElementById('telemetryTypeLegend');
  if (typeBar && typeLegend) {
    typeBar.innerHTML = `
      <span class="seg-slice semantic" style="width:${(counts.semantic / total) * 100}%"></span>
      <span class="seg-slice episodic" style="width:${(counts.episodic / total) * 100}%"></span>
      <span class="seg-slice procedural" style="width:${(counts.procedural / total) * 100}%"></span>
      <span class="seg-slice temporary" style="width:${(counts.temporary / total) * 100}%"></span>
    `;
    typeLegend.innerHTML = `
      <span class="chart-legend-item"><span class="mix-dot semantic"></span> Semantic (${counts.semantic})</span>
      <span class="chart-legend-item"><span class="mix-dot episodic"></span> Episodic (${counts.episodic})</span>
      <span class="chart-legend-item"><span class="mix-dot procedural"></span> Procedural (${counts.procedural})</span>
      <span class="chart-legend-item"><span class="mix-dot temporary"></span> Temporary (${counts.temporary})</span>
    `;
  }

  const retBar = document.getElementById('telemetryRetentionBar');
  const retLegend = document.getElementById('telemetryRetentionLegend');
  if (retBar && retLegend) {
    retBar.innerHTML = `
      <span class="seg-slice longterm" style="width:${(longTermCount / total) * 100}%"></span>
      <span class="seg-slice temporary" style="width:${(tempRetentionCount / total) * 100}%"></span>
    `;
    retLegend.innerHTML = `
      <span class="chart-legend-item"><span class="mix-dot episodic"></span> Long-Term (${longTermCount})</span>
      <span class="chart-legend-item"><span class="mix-dot temporary"></span> Session / Temp (${tempRetentionCount})</span>
    `;
  }
}

function renderTelemetryLogs() {
  const tbody = document.getElementById('teleTableBody');
  if (!tbody) return;
  if (state.processingLogs.length === 0) {
    tbody.innerHTML = '<tr><td colspan="7" style="text-align:center; padding:24px; color:var(--text-muted);">No processing logs yet. Send a message in Chat to inspect live scoring.</td></tr>';
    return;
  }

  tbody.innerHTML = state.processingLogs.map(l => `
    <tr>
      <td style="font-family:var(--font-mono); font-size:11px;">${new Date(l.timestamp).toLocaleTimeString()}</td>
      <td style="max-width:220px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">${escapeHtml(l.input)}</td>
      <td><span class="mem-tag ${escapeHtml((l.memory_type || 'other').toLowerCase())}">${escapeHtml(l.memory_type)}</span></td>
      <td style="font-family:var(--font-mono);">${l.importance_score ?? '-'}/${l.persistence_score ?? '-'}/${l.usefulness_score ?? '-'}</td>
      <td style="font-family:var(--font-mono); font-weight:700; color:var(--navy-bright);">${l.final_score ?? '-'}</td>
      <td><strong style="color:${l.decision === 'LONG_TERM' ? '#22C55E' : 'var(--text-muted)'}">${escapeHtml(l.decision)}</strong></td>
      <td>${l.stored ? 'Stored' : 'Transient'}</td>
    </tr>
  `).join('');
}
