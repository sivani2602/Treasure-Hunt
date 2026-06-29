import streamlit as st
import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import time

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Treasure Hunt RL",
    page_icon="💎",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Background */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    color: #e0e0e0;
}
[data-testid="stSidebar"] {
    background: rgba(15,12,41,0.95);
    border-right: 1px solid rgba(255,255,255,0.08);
}

/* Title block */
.hero-title {
    font-size: 2.8rem;
    font-weight: 800;
    letter-spacing: -0.5px;
    background: linear-gradient(90deg, #f7971e, #ffd200);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0;
    line-height: 1.1;
}
.hero-sub {
    font-size: 1.05rem;
    color: #a0a0c0;
    margin-top: 6px;
    margin-bottom: 24px;
}

/* Cards */
.stat-card {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 16px 20px;
    text-align: center;
}
.stat-label { font-size: 0.78rem; color: #a0a0c0; text-transform: uppercase; letter-spacing: 0.08em; }
.stat-value { font-size: 1.7rem; font-weight: 700; color: #ffd200; }

/* Mode buttons */
.stButton > button {
    border-radius: 8px;
    font-weight: 600;
    transition: transform .1s;
}
.stButton > button:hover { transform: translateY(-1px); }

/* Direction pad */
.dir-btn > button {
    width: 60px !important;
    height: 52px !important;
    font-size: 1.4rem !important;
    padding: 0 !important;
    background: rgba(255,210,0,0.12) !important;
    border: 1px solid rgba(255,210,0,0.35) !important;
    color: #ffd200 !important;
    border-radius: 8px !important;
}
.dir-btn > button:hover {
    background: rgba(255,210,0,0.28) !important;
}

/* Section headings */
h3 { color: #ffd200 !important; }
</style>
""", unsafe_allow_html=True)

# ── Q-learning helpers ────────────────────────────────────────────────────────

ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT"]
ACTION_INDEX = {a: i for i, a in enumerate(ACTIONS)}
DELTAS = {"UP": (-1, 0), "DOWN": (1, 0), "LEFT": (0, -1), "RIGHT": (0, 1)}


def move(pos, action, grid_size):
    r, c = pos
    dr, dc = DELTAS[action]
    nr, nc = r + dr, c + dc
    if 0 <= nr < grid_size and 0 <= nc < grid_size:
        return (nr, nc)
    return pos


def reward(cur, nxt, treasure, grid, obstacle_reward=-5, step_reward=-0.1, treasure_reward=100):
    if nxt == treasure:
        return treasure_reward
    if grid[nxt] == "X":
        return obstacle_reward
    if cur == nxt:          # wall bump
        return -1
    return step_reward


def train_agent(grid, grid_size, start, treasure, lr, df, episodes, epsilon=1.0):
    q_table = np.zeros((grid_size, grid_size, 4))
    max_steps = grid_size * grid_size * 2

    for _ in range(episodes):
        pos = start
        for __ in range(max_steps):
            if random.uniform(0, 1) < epsilon:
                action = random.choice(ACTIONS)
            else:
                r, c = pos
                action = ACTIONS[int(np.argmax(q_table[r, c]))]

            nxt = move(pos, action, grid_size)
            rew = reward(pos, nxt, treasure, grid)

            r, c = pos
            nr, nc = nxt
            ai = ACTION_INDEX[action]
            old_q = q_table[r, c, ai]
            max_fq = np.max(q_table[nr, nc])
            q_table[r, c, ai] = old_q + lr * (rew + df * max_fq - old_q)

            pos = nxt
            if pos == treasure or grid[pos] == "X":
                break

        epsilon = max(0.01, epsilon * 0.995)

    return q_table


def extract_path(q_table, grid, grid_size, start, treasure, max_steps=None):
    if max_steps is None:
        max_steps = grid_size * grid_size * 2
    path = [start]
    pos = start
    visited = set()
    for _ in range(max_steps):
        if pos in visited:
            return path, "stuck"
        visited.add(pos)
        r, c = pos
        action = ACTIONS[int(np.argmax(q_table[r, c]))]
        nxt = move(pos, action, grid_size)
        path.append(nxt)
        if nxt == treasure:
            return path, "found"
        if grid[nxt] == "X":
            return path, "obstacle"
        if nxt == pos:
            return path, "stuck"
        pos = nxt
    return path, "timeout"


# ── Board drawing ─────────────────────────────────────────────────────────────

PALETTE = {
    "empty":    "#1e1b4b",
    "obstacle": "#374151",
    "treasure": "#f59e0b",
    "start":    "#3b82f6",
    "agent":    "#ef4444",
    "trail":    "#6d28d9",
}


def draw_board(grid, grid_size, agent_pos, trail=None, path_so_far=None, treasure_pos=None, start_pos=None):
    fig, ax = plt.subplots(figsize=(min(grid_size, 8), min(grid_size, 8)))
    fig.patch.set_facecolor("#0f0c29")
    ax.set_facecolor("#0f0c29")

    for i in range(grid_size):
        for j in range(grid_size):
            pos = (i, j)
            if grid[pos] == "X":
                color = PALETTE["obstacle"]
            elif pos == treasure_pos:
                color = PALETTE["treasure"]
            elif pos == start_pos:
                color = PALETTE["start"]
            else:
                color = PALETTE["empty"]

            rect = plt.Rectangle(
                (j, grid_size - 1 - i), 1, 1,
                facecolor=color, edgecolor="#2d2b55", linewidth=0.8
            )
            ax.add_patch(rect)

            # Labels
            label = ""
            if pos == treasure_pos:
                label = "💎"
            elif pos == start_pos and pos != agent_pos:
                label = "S"
            if label:
                ax.text(j + 0.5, grid_size - i - 0.5, label,
                        ha="center", va="center", fontsize=12,
                        color="white", fontweight="bold")

    # Trail dots
    if trail:
        for p in trail:
            r, c = p
            ax.plot(c + 0.5, grid_size - r - 0.5,
                    "o", color=PALETTE["trail"], markersize=6, alpha=0.55)

    # Agent
    if agent_pos:
        r, c = agent_pos
        circle = plt.Circle(
            (c + 0.5, grid_size - r - 0.5), 0.3,
            color=PALETTE["agent"], zorder=5
        )
        ax.add_patch(circle)
        ax.text(c + 0.5, grid_size - r - 0.5, "A",
                ha="center", va="center",
                color="white", fontsize=10, fontweight="bold", zorder=6)

    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_xticks(np.arange(grid_size + 1))
    ax.set_yticks(np.arange(grid_size + 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.tick_params(length=0)

    # Legend
    legend_elems = [
        mpatches.Patch(color=PALETTE["start"],    label="Start"),
        mpatches.Patch(color=PALETTE["treasure"], label="Treasure"),
        mpatches.Patch(color=PALETTE["obstacle"], label="Obstacle"),
        mpatches.Patch(color=PALETTE["agent"],    label="Agent"),
    ]
    ax.legend(handles=legend_elems, loc="upper right",
              fontsize=7, facecolor="#1e1b4b",
              labelcolor="white", edgecolor="#2d2b55",
              framealpha=0.8)

    ax.set_title("Treasure Hunt Grid", color="#ffd200",
                 fontsize=11, fontweight="bold", pad=8)
    plt.tight_layout()
    return fig


# ── Session state init ────────────────────────────────────────────────────────

def init_state():
    defaults = {
        "mode": None,
        "grid": None,
        "grid_size": 5,
        "start": (0, 0),
        "treasure": (4, 4),
        "human_pos": (0, 0),
        "human_trail": [],
        "human_moves": 0,
        "human_done": False,
        "human_status": "",
        "q_table": None,
        "ai_path": None,
        "ai_status": "",
        "ai_trained": False,
        "show_ai_anim": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


def build_grid(grid_size, obstacles):
    grid = np.full((grid_size, grid_size), " ", dtype=object)
    for obs in obstacles:
        r, c = obs
        if 0 <= r < grid_size and 0 <= c < grid_size:
            grid[r, c] = "X"
    return grid


# ── Sidebar — configuration ───────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ Game Configuration")

    grid_size = st.slider("Grid Size", 3, 10, 5)

    st.markdown("**Start Position**")
    sc1, sc2 = st.columns(2)
    start_r = sc1.number_input("Row", 0, grid_size - 1, 0, key="sr")
    start_c = sc2.number_input("Col", 0, grid_size - 1, 0, key="sc")
    start = (int(start_r), int(start_c))

    st.markdown("**Treasure Position**")
    tc1, tc2 = st.columns(2)
    tre_r = tc1.number_input("Row", 0, grid_size - 1, grid_size - 1, key="tr")
    tre_c = tc2.number_input("Col", 0, grid_size - 1, grid_size - 1, key="tc")
    treasure = (int(tre_r), int(tre_c))

    st.markdown("**Obstacles**")
    num_obs = st.number_input("Number of Obstacles", 0, grid_size * grid_size - 2, 3)
    obstacles = []
    for i in range(int(num_obs)):
        oc1, oc2 = st.columns(2)
        or_ = oc1.number_input(f"Obs {i+1} Row", 0, grid_size - 1, key=f"or{i}")
        oc_ = oc2.number_input(f"Obs {i+1} Col", 0, grid_size - 1, key=f"oc{i}")
        p = (int(or_), int(oc_))
        if p != start and p != treasure:
            obstacles.append(p)

    st.markdown("---")
    st.markdown("### 🤖 RL Hyperparameters")
    lr = st.slider("Learning Rate", 0.01, 1.0, 0.1, 0.01)
    df = st.slider("Discount Factor", 0.5, 0.99, 0.9, 0.01)
    episodes = st.slider("Episodes", 100, 5000, 500, 100)

    st.markdown("---")
    if st.button("🔄 Apply & Reset Game", use_container_width=True):
        grid = build_grid(grid_size, obstacles)
        st.session_state.grid = grid
        st.session_state.grid_size = grid_size
        st.session_state.start = start
        st.session_state.treasure = treasure
        st.session_state.human_pos = start
        st.session_state.human_trail = []
        st.session_state.human_moves = 0
        st.session_state.human_done = False
        st.session_state.human_status = ""
        st.session_state.q_table = None
        st.session_state.ai_path = None
        st.session_state.ai_status = ""
        st.session_state.ai_trained = False
        st.session_state.show_ai_anim = False
        st.session_state.mode = None
        st.rerun()


# ── Auto-init grid on first load ──────────────────────────────────────────────
if st.session_state.grid is None:
    grid = build_grid(grid_size, obstacles)
    st.session_state.grid = grid
    st.session_state.grid_size = grid_size
    st.session_state.start = start
    st.session_state.treasure = treasure
    st.session_state.human_pos = start

# ── Hero header ───────────────────────────────────────────────────────────────
st.markdown("""
<div style='padding: 24px 0 8px 0;'>
  <div class='hero-title'>💎 Treasure Hunt</div>
  <div class='hero-title' style='font-size:1.6rem; font-weight:400;'>using Reinforcement Learning</div>
  <div class='hero-sub'>
    Navigate a grid-world to find the hidden treasure. Play it yourself in <b>Human Mode</b>,
    or watch a Q-learning agent learn the optimal path in <b>AI Mode</b>.
  </div>
</div>
""", unsafe_allow_html=True)

# ── Mode selector ─────────────────────────────────────────────────────────────
m1, m2, _ = st.columns([1, 1, 3])
if m1.button("👤 Human Mode", use_container_width=True):
    st.session_state.mode = "human"
    st.session_state.human_pos = st.session_state.start
    st.session_state.human_trail = []
    st.session_state.human_moves = 0
    st.session_state.human_done = False
    st.session_state.human_status = ""
if m2.button("🤖 AI Mode", use_container_width=True):
    st.session_state.mode = "ai"

st.markdown("---")

# ── MAIN CONTENT ──────────────────────────────────────────────────────────────
gs = st.session_state.grid_size
grid = st.session_state.grid
start_pos = st.session_state.start
treasure_pos = st.session_state.treasure

# ── HUMAN MODE ────────────────────────────────────────────────────────────────
if st.session_state.mode == "human":
    st.markdown("### 👤 Human Mode")
    left_col, right_col = st.columns([3, 2])

    with left_col:
        board_ph = st.empty()
        fig = draw_board(
            grid, gs,
            agent_pos=st.session_state.human_pos,
            trail=st.session_state.human_trail,
            treasure_pos=treasure_pos,
            start_pos=start_pos,
        )
        board_ph.pyplot(fig)
        plt.close(fig)

        # Status message
        if st.session_state.human_status:
            status = st.session_state.human_status
            if "Found" in status:
                st.success(status)
            elif "Game Over" in status:
                st.error(status)
            else:
                st.info(status)

    with right_col:
        st.markdown("#### 🕹️ Controls")

        # D-pad layout
        _, up_col, _ = st.columns([1, 1, 1])
        left_col2, _, right_col2 = st.columns([1, 1, 1])
        _, down_col, _ = st.columns([1, 1, 1])

        def human_move(direction):
            if st.session_state.human_done:
                return
            pos = st.session_state.human_pos
            nxt = move(pos, direction, gs)
            st.session_state.human_trail.append(pos)
            st.session_state.human_moves += 1
            st.session_state.human_pos = nxt
            if nxt == treasure_pos:
                st.session_state.human_done = True
                st.session_state.human_status = "🎉 Treasure Found! You win!"
            elif grid[nxt] == "X":
                st.session_state.human_done = True
                st.session_state.human_status = "💥 Game Over! You hit an obstacle!"

        with up_col:
            st.markdown('<div class="dir-btn">', unsafe_allow_html=True)
            if st.button("⬆️", key="up"):
                human_move("UP"); st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

        with left_col2:
            st.markdown('<div class="dir-btn">', unsafe_allow_html=True)
            if st.button("⬅️", key="left"):
                human_move("LEFT"); st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

        with right_col2:
            st.markdown('<div class="dir-btn">', unsafe_allow_html=True)
            if st.button("➡️", key="right"):
                human_move("RIGHT"); st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

        with down_col:
            st.markdown('<div class="dir-btn">', unsafe_allow_html=True)
            if st.button("⬇️", key="down"):
                human_move("DOWN"); st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

        if st.button("🔄 Restart", use_container_width=True):
            st.session_state.human_pos = start_pos
            st.session_state.human_trail = []
            st.session_state.human_moves = 0
            st.session_state.human_done = False
            st.session_state.human_status = ""
            st.rerun()

        # Stats
        st.markdown("---")
        st.markdown("#### 📊 Statistics")
        r, c = st.session_state.human_pos
        tr, tc = treasure_pos
        manhattan = abs(r - tr) + abs(c - tc)

        s1, s2 = st.columns(2)
        s1.markdown(f"""<div class='stat-card'>
            <div class='stat-label'>Moves Made</div>
            <div class='stat-value'>{st.session_state.human_moves}</div>
        </div>""", unsafe_allow_html=True)
        s2.markdown(f"""<div class='stat-card'>
            <div class='stat-label'>Distance Left</div>
            <div class='stat-value'>{manhattan}</div>
        </div>""", unsafe_allow_html=True)

        st.markdown(f"""
        <div style='margin-top:12px; padding:10px 14px;
             background:rgba(255,255,255,0.05); border-radius:8px;
             font-size:0.85rem; color:#a0a0c0;'>
            📍 Current Position: <b style='color:#ffd200;'>({r}, {c})</b><br>
            🎯 Treasure At: <b style='color:#ffd200;'>({tr}, {tc})</b>
        </div>""", unsafe_allow_html=True)

    # Celebration
    if st.session_state.human_done and "Found" in st.session_state.human_status:
        st.balloons()

# ── AI MODE ───────────────────────────────────────────────────────────────────
elif st.session_state.mode == "ai":
    st.markdown("### 🤖 AI Mode — Q-Learning Agent")

    left_col, right_col = st.columns([3, 2])

    with right_col:
        st.markdown("#### 📊 Statistics")

        if not st.session_state.ai_trained:
            st.info("Train the agent to see statistics.")
        else:
            path = st.session_state.ai_path or []
            status = st.session_state.ai_status

            stat_color = "#22c55e" if status == "found" else "#ef4444"
            stat_emoji = "✅" if status == "found" else ("💥" if status == "obstacle" else "⚠️")
            stat_label = "Treasure Found!" if status == "found" else (
                "Hit Obstacle!" if status == "obstacle" else "Agent Stuck / Timeout"
            )

            st.markdown(f"""<div class='stat-card' style='border-color:{stat_color};'>
                <div class='stat-label'>Result</div>
                <div class='stat-value' style='color:{stat_color}; font-size:1.1rem;'>
                    {stat_emoji} {stat_label}
                </div>
            </div>""", unsafe_allow_html=True)

            s1, s2 = st.columns(2)
            s1.markdown(f"""<div class='stat-card' style='margin-top:10px;'>
                <div class='stat-label'>Steps Taken</div>
                <div class='stat-value'>{len(path)-1}</div>
            </div>""", unsafe_allow_html=True)
            s2.markdown(f"""<div class='stat-card' style='margin-top:10px;'>
                <div class='stat-label'>Episodes</div>
                <div class='stat-value'>{episodes}</div>
            </div>""", unsafe_allow_html=True)

            st.markdown("---")
            st.markdown("**Full Path:**")
            st.code(" → ".join([f"({r},{c})" for r, c in path]), language=None)

        st.markdown("---")
        train_btn = st.button("🚀 Train Agent", use_container_width=True, type="primary")
        if st.session_state.ai_trained:
            replay_btn = st.button("▶️ Replay Animation", use_container_width=True)
        else:
            replay_btn = False

    with left_col:
        board_ph = st.empty()

        if not st.session_state.ai_trained:
            # Show static board before training
            fig = draw_board(grid, gs, agent_pos=start_pos,
                             treasure_pos=treasure_pos, start_pos=start_pos)
            board_ph.pyplot(fig)
            plt.close(fig)

        if train_btn:
            with st.spinner("🧠 Training Q-Learning agent…"):
                q_table = train_agent(
                    grid, gs, start_pos, treasure_pos, lr, df, episodes
                )
                path, status = extract_path(q_table, grid, gs, start_pos, treasure_pos)
                st.session_state.q_table = q_table
                st.session_state.ai_path = path
                st.session_state.ai_status = status
                st.session_state.ai_trained = True
                st.session_state.show_ai_anim = True

        if st.session_state.ai_trained and (st.session_state.show_ai_anim or replay_btn):
            st.session_state.show_ai_anim = False
            path = st.session_state.ai_path

            for step_idx in range(len(path)):
                fig = draw_board(
                    grid, gs,
                    agent_pos=path[step_idx],
                    trail=path[:step_idx],
                    treasure_pos=treasure_pos,
                    start_pos=start_pos,
                )
                board_ph.pyplot(fig)
                plt.close(fig)
                time.sleep(0.45)

            if st.session_state.ai_status == "found":
                st.balloons()
                with right_col:
                    st.success("🎉 Treasure Found! Agent succeeded!")
            elif st.session_state.ai_status == "obstacle":
                with right_col:
                    st.error("💥 Agent hit an obstacle. Try more training episodes.")
            else:
                with right_col:
                    st.warning("⚠️ Agent got stuck. Try more episodes or adjust hyperparameters.")

        elif st.session_state.ai_trained and not st.session_state.show_ai_anim:
            # Show final frame
            path = st.session_state.ai_path
            fig = draw_board(
                grid, gs,
                agent_pos=path[-1],
                trail=path[:-1],
                treasure_pos=treasure_pos,
                start_pos=start_pos,
            )
            board_ph.pyplot(fig)
            plt.close(fig)

# ── No mode selected ──────────────────────────────────────────────────────────
else:
    st.markdown("""
    <div style='text-align:center; padding: 60px 0;
         background:rgba(255,255,255,0.03); border-radius:16px;
         border: 1px dashed rgba(255,210,0,0.25);'>
        <div style='font-size:3rem;'>🗺️</div>
        <div style='font-size:1.3rem; color:#ffd200; font-weight:600; margin-top:12px;'>
            Choose a Mode to Begin
        </div>
        <div style='color:#a0a0c0; margin-top:8px; font-size:0.95rem;'>
            Use the buttons above to play as a human or watch the AI agent learn.
        </div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.markdown("""<div class='stat-card' style='margin-top:24px;'>
        <div class='stat-label'>Algorithm</div>
        <div class='stat-value' style='font-size:1.1rem;'>Q-Learning</div>
    </div>""", unsafe_allow_html=True)
    c2.markdown("""<div class='stat-card' style='margin-top:24px;'>
        <div class='stat-label'>Exploration</div>
        <div class='stat-value' style='font-size:1.1rem;'>ε-Greedy</div>
    </div>""", unsafe_allow_html=True)
    c3.markdown("""<div class='stat-card' style='margin-top:24px;'>
        <div class='stat-label'>Actions</div>
        <div class='stat-value' style='font-size:1.1rem;'>↑ ↓ ← →</div>
    </div>""", unsafe_allow_html=True)