import streamlit as st
import streamlit.components.v1 as components
import cv2
import math
import base64
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision

st.set_page_config(page_title="居眠り・頬杖監視AI", layout="centered")
st.title("📚 顔認識監視AI：居眠り・頬杖アラート")

# 状態管理
if "is_running" not in st.session_state:
    st.session_state.is_running = False
if "danger_streak" not in st.session_state:
    st.session_state.danger_streak = 0
if "shot_count" not in st.session_state:
    st.session_state.shot_count = 0  # 撮影回数をカウントして毎回タイマーを確実に再起動させる

# 1. 上部コントロールボタン
col1, col2 = st.columns([1, 1])
with col1:
    if not st.session_state.is_running:
        if st.button("▶ 監視を開始する", type="primary", use_container_width=True):
            st.session_state.is_running = True
            st.session_state.danger_streak = 0
            st.session_state.shot_count += 1
            st.rerun()
    else:
        if st.button("⏹ 監視を停止する", type="secondary", use_container_width=True):
            st.session_state.is_running = False
            st.session_state.danger_streak = 0
            st.rerun()

with col2:
    if st.session_state.is_running:
        st.info("🟢 自動監視中...")
    else:
        st.warning("⏸ 待機中（「監視を開始する」でスタート）")

# サイドバー設定
st.sidebar.header("⚙️ 判定感度の設定")
interval_sec = st.sidebar.slider("撮影・判定の間隔（秒）", 1.0, 20.0, 5.0, 1.0)
alarm_streak_limit = st.sidebar.slider("何回連続で検知したら音を鳴らすか", 1, 5, 2, 1)
eye_thresh = st.sidebar.slider("目閉じ判定のしきい値（高いほど厳しい）", 0.3, 0.85, 0.60, 0.05)
pitch_thresh = st.sidebar.slider("うつむき判定のしきい値（低いほど厳しい）", 0.15, 0.40, 0.25, 0.01)
cheek_dist_thresh = st.sidebar.slider("頬杖の距離しきい値（高いほど検知しやすい）", 0.05, 0.25, 0.15, 0.01)

# AIモデルの読み込み
@st.cache_resource
def load_models():
    BaseOptions = mp.tasks.BaseOptions
    VisionRunningMode = mp.tasks.vision.RunningMode
#顔の
    face_options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path='face_landmarker.task'),
        running_mode=VisionRunningMode.IMAGE,
        output_face_blendshapes=True,
        num_faces=1
    )
    hand_options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=2
    )
    return (
        vision.FaceLandmarker.create_from_options(face_options),
        vision.HandLandmarker.create_from_options(hand_options)
    )

face_landmarker, hand_landmarker = load_models()

# 判定
def check_sleepiness(face_result, hand_result):
    warnings = []
    if not face_result.face_landmarks:
        return ["顔が検出できません（突っ伏し・離席の可能性）"]

    face_landmarks = face_result.face_landmarks[0]
    blendshapes = face_result.face_blendshapes[0]

    # 1. 目を閉じているか
    scores = {b.category_name: b.score for b in blendshapes}
    left_eye = scores.get('eyeBlinkLeft', 0)
    right_eye = scores.get('eyeBlinkRight', 0)
    if left_eye > eye_thresh and right_eye > eye_thresh:
        warnings.append(f"目を閉じています (閉眼度: {left_eye:.2f})")

    # 2. 顔を伏せているか
    forehead_y = face_landmarks[10].y
    nose_y = face_landmarks[1].y
    chin_y = face_landmarks[152].y
    face_height = chin_y - forehead_y
    nose_to_chin = chin_y - nose_y
    if face_height > 0 and (nose_to_chin / face_height) < pitch_thresh:
        warnings.append("顔を深く伏せています（うつむき）")

    # 3. 頬杖をついているか
    if hand_result.hand_landmarks:
        cheek_points = [face_landmarks[234], face_landmarks[454]]
        for hand_landmarks in hand_result.hand_landmarks:
            for hand_idx in [8, 9, 12]:
                hx, hy = hand_landmarks[hand_idx].x, hand_landmarks[hand_idx].y
                for cheek in cheek_points:
                    if math.hypot(hx - cheek.x, hy - cheek.y) < cheek_dist_thresh:
                        warnings.append("頬杖をついています")
                        break
                if "頬杖をついています" in warnings:
                    break

    if not warnings:
        return ["集中しています（正常）"]
    return warnings

# 隠しテキスト入力欄
b64_data = st.text_input("frame_data", key="frame_data", label_visibility="collapsed")
st.markdown("""
    <style>
    div[data-testid="stTextInput"]:has(input[aria-label="frame_data"]) {
        display: none;
    }
    </style>
""", unsafe_allow_html=True)

# 受信データがあればカウントを進めてAI判定を実行
ai_results = None
annotated_img = None

if b64_data and b64_data.startswith("data:image/jpeg;base64,"):
    try:
        # タイムスタンプと画像データを分離して毎回新しい入力として処理
        header_and_b64 = b64_data.split("|")[0]
        raw_b64 = header_and_b64.split(",")[1]
        img_bytes = base64.b64decode(raw_b64)
        img_np = np.frombuffer(img_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(img_np, cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

        face_result = face_landmarker.detect(mp_image)
        hand_result = hand_landmarker.detect(mp_image)
        ai_results = check_sleepiness(face_result, hand_result)

        if st.session_state.is_running:
            st.session_state.shot_count += 1
            if "集中しています（正常）" in ai_results:
                st.session_state.danger_streak = 0
            else:
                st.session_state.danger_streak += 1

        annotated = cv2.flip(img_rgb, 1)
        h, w, _ = annotated.shape
        if face_result.face_landmarks:
            for lm in face_result.face_landmarks[0]:
                cv2.circle(annotated, (int((1.0 - lm.x) * w), int(lm.y * h)), 2, (0, 255, 0), -1)
        if hand_result.hand_landmarks:
            for hand_lms in hand_result.hand_landmarks:
                for lm in hand_lms:
                    cv2.circle(annotated, (int((1.0 - lm.x) * w), int(lm.y * h)), 4, (255, 0, 0), -1)
        annotated_img = annotated
    except Exception as e:
        pass

# 2.リアルタイムカメラ
st.markdown("### 📷 リアルタイムカメラ（プレビュー）")

is_run_js = "true" if st.session_state.is_running else "false"
play_beep_js = "true" if (st.session_state.is_running and st.session_state.danger_streak >= alarm_streak_limit) else "false"
ms = int(interval_sec * 1000)
current_shot = st.session_state.shot_count

# コメント内に current_shot を埋め込むことで、毎回必ず新しいスクリプトとしてタイマーが起動
components.html(f"""
<!-- shot_id: {current_shot} -->
<div style="text-align:center;">
    <video id="cam_video" width="320" height="240" autoplay playsinline muted style="border-radius:8px; border:2px solid #ccc; transform: scaleX(-1); background:#111;"></video>
    <canvas id="cam_canvas" width="320" height="240" style="display:none;"></canvas>
    <div id="cam_msg" style="font-size:12px; color:#666; margin-top:4px;">カメラを起動中...</div>
</div>
<script>
(async function() {{
    const video = document.getElementById('cam_video');
    const canvas = document.getElementById('cam_canvas');
    const msg = document.getElementById('cam_msg');
    const isRunning = {is_run_js};
    const playBeep = {play_beep_js};
    const shotId = {current_shot};

    if (playBeep) {{
        try {{
            const ctx = new (window.AudioContext || window.webkitAudioContext)();
            if (ctx.state === 'suspended') {{
                await ctx.resume();
            }}
            const osc = ctx.createOscillator();
            const gain = ctx.createGain();
            osc.type = 'sine';
            osc.frequency.setValueAtTime(523.25, ctx.currentTime);
            gain.gain.setValueAtTime(0.15, ctx.currentTime);
            osc.connect(gain);
            gain.connect(ctx.destination);
            osc.start();
            osc.stop(ctx.currentTime + 0.25);
        }} catch(e) {{}}
    }}

    let stream = window.parent._myCamStream;
    let isAlive = false;
    if (stream) {{
        const tracks = stream.getVideoTracks();
        if (tracks.length > 0 && tracks[0].readyState === 'live') {{
            isAlive = true;
        }}
    }}

    try {{
        if (!isAlive) {{
            stream = await navigator.mediaDevices.getUserMedia({{
                video: {{ width: {{ ideal: 320 }}, height: {{ ideal: 240 }} }},
                audio: false
            }});
            window.parent._myCamStream = stream;
        }}
        video.srcObject = stream;
        await video.play();
       msg.innerText = isRunning ? "カメラ映像 正常表示中（監視中）" : "カメラ映像 正常表示中（待機中）";
    }} catch (err) {{
        msg.innerText = "カメラエラー: " + err.message;
        return;
    }}

    if (isRunning) {{
        setTimeout(() => {{
            if (video.readyState >= 2 && video.videoWidth > 0) {{
                const ctx = canvas.getContext('2d');
                ctx.drawImage(video, 0, 0, 320, 240);
                // 末尾にタイムスタンプを付けて毎回確実にchangeイベントを発火させる
                const dataUrl = canvas.toDataURL('image/jpeg', 0.65) + "|" + Date.now();

                const doc = window.parent.document;
                const input = doc.querySelector('input[aria-label="frame_data"]');
                if (input) {{
                    const nativeInputValueSetter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value").set;
                    nativeInputValueSetter.call(input, dataUrl);
                    input.dispatchEvent(new Event('input', {{ bubbles: true }}));
                    input.dispatchEvent(new KeyboardEvent('keydown', {{ key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true }}));
                }}
            }}
        }}, {ms});
    }}
}})();
</script>
""", height=275)


# 3.AI判定結果

st.markdown("### 🤖 AI判定結果")
status_placeholder = st.empty()
image_placeholder = st.empty()

if ai_results is not None and annotated_img is not None:
    is_ok = ("集中しています（正常）" in ai_results)
    if is_ok:
        status_placeholder.success("✅ " + " / ".join(ai_results))
    else:
        streak = st.session_state.danger_streak
        if streak < alarm_streak_limit:
            status_placeholder.warning(f"⚠️ 様子見中 ({streak}/{alarm_streak_limit}回目): " + " / ".join(ai_results))
        else:
            status_placeholder.error(f"🚨 寝落ち・姿勢警告 ({streak}回連続): " + " / ".join(ai_results))
    image_placeholder.image(annotated_img, caption="AI判定結果（緑：顔 / 赤：手）", width=320)
else:
    status_placeholder.info("「▶ 監視を開始する」を押すと、ここに判定結果が表示されます。")
