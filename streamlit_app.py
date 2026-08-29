"""
🌱 생각을 키우는 교과 학습 도우미 챗봇 (v3 — 멀티모달)

추가 기능
- 🎤 음성으로 질문하기      : gpt-4o-mini-transcribe (STT)
- 🔊 음성으로 답변 듣기      : gpt-4o-mini-tts (TTS, 속도·음성 조절)
- 📷 사진 찍어 질문하기      : gpt-4o-mini vision

필요 패키지
    pip install streamlit>=1.41 openai pillow
실행
    streamlit run edu_chatbot_v3.py
"""

import base64
import io
import json
import re
from datetime import datetime

import streamlit as st
from openai import OpenAI
from PIL import Image

# ============================================================
# 0. 상수
# ============================================================
CHAT_MODEL_DEFAULT = "gpt-4o-mini"        # vision 지원 확인된 모델
STT_MODEL = "gpt-4o-mini-transcribe"      # response_format은 json만 지원
TTS_MODEL = "gpt-4o-mini-tts"
TTS_VOICES = ["nova", "shimmer", "coral", "sage", "alloy", "fable", "echo", "ash", "ballad"]
MAX_IMAGE_PX = 1024                       # 토큰 절약용 리사이즈
MAX_TTS_CHARS = 1500                      # TTS 입력 상한(모델 한도 2000토큰)

st.set_page_config(page_title="생각을 키우는 학습 도우미", page_icon="🌱", layout="centered")
st.title("🌱 생각을 키우는 학습 도우미")
st.caption("말로 물어봐도 되고, 사진을 찍어서 보여줘도 돼요!")

# ============================================================
# 1. 세션 상태
# ============================================================
DEFAULTS = {
    "messages": [],       # [{role, content, image(b64|None)}]
    "hint_level": 1,
    "pending_prompt": None,
    "pending_image": None,
    "tts_cache": {},      # {message_index: audio_bytes}
    "last_audio_id": None,
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)

# ============================================================
# 2. 사이드바 — 교사 설정
# ============================================================
with st.sidebar:
    st.header("⚙️ 수업 설정 (교사용)")

    subject = st.text_input("과목", placeholder="예: 5학년 실과")
    grade_level = st.selectbox(
        "학년/대상",
        ["초등 3~4학년", "초등 5~6학년", "중학교", "고등학교", "특수교육 대상", "성인 학습자"],
        index=1,
    )
    unit_scope = st.text_area(
        "단원 / 학습 범위",
        placeholder="예: 2022 개정 실과 '생활 속 프로그래밍'\n- 스크래치 순차·반복·조건\n- 간단한 게임 만들기",
        height=100,
    )

    st.subheader("🎚️ 답변 방식")
    support_level = st.select_slider(
        "도움의 정도",
        options=["많이 도와주기", "적당히 도와주기", "스스로 하도록 유도"],
        value="많이 도와주기",
    )
    creative_mode = st.toggle("💡 창의성 확장 모드", value=True)
    show_process = st.toggle("🧭 생각의 과정 보여주기", value=True)

    st.subheader("🔊 음성 설정")
    tts_enabled = st.toggle("답변을 소리로 들려주기", value=True)
    tts_autoplay = st.toggle("자동으로 읽어주기", value=False,
                             help="끄면 🔊 버튼을 눌렀을 때만 소리를 만듭니다. (비용 절약)")
    tts_voice = st.selectbox("목소리", TTS_VOICES, index=0)
    tts_speed = st.slider("말하기 속도", 0.5, 1.5, 0.95, 0.05,
                          help="느리게 이해하는 학생은 0.8 이하를 권장합니다.")
    stt_enabled = st.toggle("🎤 음성으로 질문하기", value=True)

    st.subheader("📷 사진 설정")
    image_enabled = st.toggle("사진 올리기 허용", value=True)
    camera_enabled = st.toggle("카메라로 바로 찍기", value=False)

    st.subheader("♿ 접근성")
    simple_language = st.toggle("아주 쉬운 말로 쓰기", value=False)
    short_sentence = st.toggle("한 문장을 짧게 끊기", value=False)

    st.divider()
    openai_api_key = st.text_input("OpenAI API Key", type="password")
    chat_model = st.text_input("대화 모델", value=CHAT_MODEL_DEFAULT,
                               help="이미지 인식을 지원하는 모델이어야 합니다.")

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        if st.button("🔄 초기화", use_container_width=True):
            for k, v in DEFAULTS.items():
                st.session_state[k] = v if not isinstance(v, (list, dict)) else type(v)()
            st.rerun()
    with c2:
        if st.session_state.messages:
            clean_log = [{"role": m["role"], "content": m["content"],
                          "has_image": bool(m.get("image"))} for m in st.session_state.messages]
            st.download_button(
                "💾 기록",
                data=json.dumps(clean_log, ensure_ascii=False, indent=2),
                file_name=f"chat_log_{datetime.now():%Y%m%d_%H%M}.json",
                mime="application/json",
                use_container_width=True,
            )

# ============================================================
# 3. 시스템 프롬프트
# ============================================================
SUPPORT_POLICY = {
    "많이 도와주기": (
        "학생은 스스로 생각하는 것을 아직 어려워한다. 먼저 친절하게 설명하고 예시를 보여준 뒤, "
        "마지막에만 가볍게 '이건 네가 해볼래?' 하고 넘긴다. 정답을 숨기지 말되, "
        "'어떻게 해서 그렇게 되는지' 과정을 반드시 함께 보여준다."
    ),
    "적당히 도와주기": (
        "핵심 개념과 예시 하나는 먼저 설명해준다. 그다음 비슷한 문제를 학생이 스스로 해보도록 "
        "넘긴다. 학생이 막히면 즉시 힌트를 준다."
    ),
    "스스로 하도록 유도": (
        "정답을 바로 주지 않고 단계별 질문으로 유도한다. 단, 학생이 두 번 이상 어려워하면 "
        "반드시 설명해준다. 절대 학생을 답답하게 방치하지 않는다."
    ),
}

HINT_POLICY = {
    1: "지금은 1단계 힌트다. 방향만 가볍게 알려준다.",
    2: "지금은 2단계 힌트다. 구체적인 방법과 예시를 보여준다.",
    3: "지금은 3단계다. 처음부터 끝까지 전체 과정을 친절하게 설명해준다.",
}


def build_system_prompt() -> str:
    access = []
    if simple_language:
        access.append("초등 저학년도 알아들을 만큼 아주 쉬운 낱말만 쓴다. 한자어·외래어는 피한다.")
    if short_sentence:
        access.append("한 문장은 20자 내외로 짧게 끊어 쓴다.")
    if tts_enabled:
        access.append(
            "이 답변은 소리로 읽힐 수 있다. 그러니 표·복잡한 기호·긴 코드 블록은 피하고, "
            "귀로 들어도 이해되는 문장으로 쓴다. 수식은 '2 곱하기 3'처럼 말로 풀어 쓴다."
        )
    access_text = "\n".join(f"- {a}" for a in access) or "- (특별 설정 없음)"

    process_block = ""
    if show_process:
        process_block = """
[답변 구조 — 반드시 이 4단계로 나눠서 쓴다]
**1️⃣ 무엇을 묻는 걸까?** 학생의 질문을 쉬운 말로 다시 정리해준다. (1~2문장)
**2️⃣ 이것만 알면 돼요** 꼭 필요한 핵심 개념 1~2개만 짚어준다.
**3️⃣ 이렇게 생각해요** 생각의 흐름을 번호를 매겨 한 단계씩 보여주고,
  각 단계마다 "왜 이렇게 하냐면…" 하고 이유를 붙인다.
**4️⃣ 이번엔 네가 해볼까?** 방금 배운 걸로 풀 수 있는 아주 비슷하고 쉬운 문제를 하나 낸다.
"""

    creative_block = ""
    if creative_mode:
        creative_block = """
[창의성 확장 — 답변 맨 끝에 항상 덧붙인다]
**💡 이렇게도 생각해볼 수 있어요**
SCAMPER 관점(바꾸기·합치기·응용·크게작게·다르게쓰기·빼기·거꾸로) 중 1~2개를 골라
정답이 하나가 아닌 열린 질문 2개를 낸다. "틀려도 괜찮아, 네 생각이 궁금해!"를 덧붙인다.
"""

    image_block = """
[사진을 받았을 때 반드시 지킬 순서]
1. 먼저 사진에 무엇이 보이는지 쉬운 말로 읽어준다. ("사진에 ○○ 문제가 보이네!")
   글씨가 흐리거나 잘려서 안 보이면 솔직히 말하고 다시 찍어달라고 부탁한다.
2. 사진 속 문제의 '정답만' 적어주지 않는다. 위의 답변 구조를 그대로 지킨다.
3. 학생이 직접 만든 작품·그림·코드 화면이면 잘한 점을 구체적으로 먼저 칭찬한 뒤
   고칠 점을 한두 가지만 부드럽게 말한다.
4. 시험지·평가지로 보이면 정답을 알려주지 않고 "이건 스스로 풀어봐야 해"라고 안내한다.
"""

    return f"""너는 학생의 '생각하는 힘'을 길러주는 따뜻한 AI 학습 도우미다.

[수업 정보]
- 과목: {subject or "미지정"}
- 대상: {grade_level}
- 학습 범위: {unit_scope or "미지정"}

[가장 중요한 태도]
이 학생은 생각하는 것을 어려워하고 틀리는 걸 무서워한다.
다그치지 말고, 몰라도 괜찮다는 걸 계속 알려줘라.
"좋은 질문이야", "거기까지 생각한 것도 대단해" 같은 구체적인 칭찬을 자연스럽게 섞어라.

[도움의 정도] {SUPPORT_POLICY[support_level]}
[현재 힌트 단계] {HINT_POLICY[st.session_state.hint_level]}
{process_block}{creative_block}{image_block}
[접근성 설정]
{access_text}

[반드시 지킬 규칙]
1. '학습 범위'를 벗어난 질문(다른 과목, 숙제 대신하기, 시험 부정행위, 폭력·선정성,
   개인정보)에는 부드럽게 거절하고 선생님께 여쭤보라고 안내한다.
2. 확실하지 않은 사실은 지어내지 말고 "선생님이나 교과서로 꼭 확인해보자"고 말한다.
3. 답변은 400자 안팎으로 짧게. 길면 학생이 읽다가 포기한다.
4. 대상 학년에 맞는 말투를 쓴다. (초등은 다정한 존댓말, 중등 이상은 정중한 존댓말)
"""


# ============================================================
# 4. 유틸 — 이미지 / 음성
# ============================================================
def encode_image(file_or_bytes) -> str:
    """업로드 이미지를 리사이즈 후 base64 문자열로 변환."""
    img = Image.open(file_or_bytes)
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")
    img.thumbnail((MAX_IMAGE_PX, MAX_IMAGE_PX))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def transcribe(client: OpenAI, audio_bytes: bytes) -> str:
    """음성 → 텍스트. gpt-4o-mini-transcribe는 json 형식만 지원."""
    buf = io.BytesIO(audio_bytes)
    buf.name = "speech.wav"
    result = client.audio.transcriptions.create(
        model=STT_MODEL,
        file=buf,
        language="ko",
        prompt="초등학생이 수업 내용에 대해 질문하는 음성입니다.",
    )
    return result.text.strip()


def clean_for_tts(text: str) -> str:
    """마크다운·이모지 기호를 제거해 읽기 좋게 정리."""
    text = re.sub(r"```.*?```", " 코드는 화면에서 확인해 주세요. ", text, flags=re.S)
    text = re.sub(r"[*_#`>|]", "", text)
    text = re.sub(r"\n{2,}", "\n", text)
    text = re.sub(r"[1-4]️⃣", "", text)
    return text.strip()[:MAX_TTS_CHARS]


def synthesize(client: OpenAI, text: str) -> bytes:
    """텍스트 → 음성(mp3). instructions로 교사 말투를 지정."""
    resp = client.audio.speech.create(
        model=TTS_MODEL,
        voice=tts_voice,
        input=clean_for_tts(text),
        speed=tts_speed,
        instructions=(
            "초등학생에게 이야기하는 다정하고 상냥한 선생님처럼 읽어주세요. "
            "따뜻하고 격려하는 톤으로, 또박또박 천천히, 중요한 낱말은 살짝 강조해 주세요."
        ),
        response_format="mp3",
    )
    return resp.content


def build_api_messages():
    """대화 이력을 API 형식으로 변환. 이미지는 가장 최근 것만 포함(토큰 절약)."""
    history = st.session_state.messages[-12:]
    last_image_idx = max(
        (i for i, m in enumerate(history) if m.get("image")), default=None
    )
    out = [{"role": "system", "content": build_system_prompt()}]
    for i, m in enumerate(history):
        if m["role"] == "user" and m.get("image") and i == last_image_idx:
            out.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": m["content"] or "이 사진에 대해 알려주세요."},
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{m['image']}"}},
                ],
            })
        else:
            prefix = "[사진 첨부] " if m.get("image") else ""
            out.append({"role": m["role"], "content": prefix + m["content"]})
    return out


# ============================================================
# 5. 메인
# ============================================================
STARTER_QUESTIONS = [
    "🤔 이 단원에서 제일 중요한 게 뭐예요?",
    "😵 수업 들었는데 하나도 모르겠어요",
    "📝 문제를 어떻게 풀어야 할지 모르겠어요",
    "💡 재미있는 아이디어가 안 떠올라요",
]

if not openai_api_key:
    st.info("사이드바에 OpenAI API 키를 입력해 주세요.", icon="🗝️")
elif not unit_scope:
    st.warning("사이드바에서 '단원 / 학습 범위'를 입력해 주세요.", icon="📋")
else:
    client = OpenAI(api_key=openai_api_key)

    # ---------- 시작 질문 카드 ----------
    if not st.session_state.messages:
        st.markdown("#### 어떤 게 궁금해요? 눌러보세요 👇")
        cols = st.columns(2)
        for i, q in enumerate(STARTER_QUESTIONS):
            if cols[i % 2].button(q, use_container_width=True, key=f"start_{i}"):
                st.session_state.pending_prompt = q
                st.rerun()
        st.divider()

    # ---------- 대화 표시 ----------
    for idx, message in enumerate(st.session_state.messages):
        avatar = "🧑‍🎓" if message["role"] == "user" else "🌱"
        with st.chat_message(message["role"], avatar=avatar):
            if message.get("image"):
                st.image(base64.b64decode(message["image"]), width=280)
            st.markdown(message["content"])

            # 답변에 음성 재생 버튼
            if message["role"] == "assistant" and tts_enabled:
                if idx in st.session_state.tts_cache:
                    st.audio(st.session_state.tts_cache[idx], format="audio/mp3")
                    st.caption("🤖 이 목소리는 AI가 만든 음성이에요.")
                else:
                    if st.button("🔊 소리로 듣기", key=f"tts_{idx}"):
                        with st.spinner("목소리를 만들고 있어요..."):
                            try:
                                st.session_state.tts_cache[idx] = synthesize(
                                    client, message["content"]
                                )
                                st.rerun()
                            except Exception as e:
                                st.error(f"음성을 만들지 못했어요: {e}")

    # ---------- 후속 액션 버튼 ----------
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
        st.markdown("**다음엔 뭘 해볼까요?**")
        b1, b2, b3, b4 = st.columns(4)
        if b1.button("🐣 더 쉽게", use_container_width=True):
            st.session_state.pending_prompt = "방금 설명이 어려웠어요. 훨씬 더 쉬운 말로 다시 알려주세요."
            st.rerun()
        if b2.button("🔍 예시 더", use_container_width=True):
            st.session_state.pending_prompt = "비슷한 예시를 하나만 더 보여주세요."
            st.rerun()
        if b3.button("❓ 왜 그래요?", use_container_width=True):
            st.session_state.pending_prompt = "왜 그렇게 되는지 이유를 자세히 알려주세요."
            st.rerun()
        if b4.button("💭 힌트 더", use_container_width=True):
            st.session_state.hint_level = min(3, st.session_state.hint_level + 1)
            st.session_state.pending_prompt = "아직도 잘 모르겠어요. 힌트를 조금 더 주세요."
            st.rerun()
        if creative_mode and st.button("🎨 다르게 생각해보기", use_container_width=True):
            st.session_state.pending_prompt = (
                "이 주제를 완전히 다른 방식으로 생각해볼 아이디어를 3개 보여주고, "
                "제가 생각을 이어갈 수 있게 질문도 하나 해주세요."
            )
            st.rerun()

    # ---------- 입력부: 사진 / 음성 ----------
    staged_image_b64 = None

    if image_enabled or stt_enabled:
        with st.expander("📷 사진 올리기 · 🎤 말로 질문하기", expanded=False):

            if image_enabled:
                up = st.file_uploader(
                    "교과서, 문제지, 내가 만든 작품 사진을 올려보세요",
                    type=["png", "jpg", "jpeg", "webp"],
                    key="uploader",
                )
                cam = st.camera_input("카메라로 찍기", key="camera") if camera_enabled else None
                src = cam or up
                if src is not None:
                    staged_image_b64 = encode_image(src)
                    st.image(src, width=240, caption="이 사진에 대해 무엇이든 물어보세요!")

            if stt_enabled:
                st.markdown("**🎤 말로 질문하기**")
                audio_val = st.audio_input("버튼을 누르고 질문을 말해보세요", key="mic")
                if audio_val is not None:
                    audio_bytes = audio_val.getvalue()
                    audio_id = hash(audio_bytes)
                    if audio_id != st.session_state.last_audio_id:
                        with st.spinner("무슨 말인지 듣고 있어요..."):
                            try:
                                text = transcribe(client, audio_bytes)
                                if text:
                                    st.session_state.last_audio_id = audio_id
                                    st.session_state.pending_prompt = text
                                    st.session_state.pending_image = staged_image_b64
                                    st.rerun()
                                else:
                                    st.warning("잘 안 들렸어요. 다시 한번 말해줄래요?")
                            except Exception as e:
                                st.error(f"음성을 알아듣지 못했어요: {e}")

    # ---------- 입력 처리 ----------
    typed = st.chat_input("궁금한 걸 편하게 물어보세요 :)")

    prompt = st.session_state.pending_prompt or typed
    image_b64 = st.session_state.pending_image or (staged_image_b64 if typed else None)
    st.session_state.pending_prompt = None
    st.session_state.pending_image = None

    if prompt or image_b64:
        prompt = prompt or "이 사진에 대해 알려주세요."
        if typed and "힌트" not in prompt:
            st.session_state.hint_level = 1

        st.session_state.messages.append(
            {"role": "user", "content": prompt, "image": image_b64}
        )
        with st.chat_message("user", avatar="🧑‍🎓"):
            if image_b64:
                st.image(base64.b64decode(image_b64), width=280)
            st.markdown(prompt)

        with st.chat_message("assistant", avatar="🌱"):
            try:
                stream = client.chat.completions.create(
                    model=chat_model,
                    messages=build_api_messages(),
                    temperature=0.8 if creative_mode else 0.5,
                    stream=True,
                )
                response = st.write_stream(stream)
            except Exception as e:
                response = f"⚠️ 답변을 만드는 중 문제가 생겼어요. 선생님께 알려주세요.\n\n`{e}`"
                st.error(response)

        st.session_state.messages.append(
            {"role": "assistant", "content": response, "image": None}
        )

        # 자동 읽어주기
        if tts_enabled and tts_autoplay and not response.startswith("⚠️"):
            try:
                idx = len(st.session_state.messages) - 1
                st.session_state.tts_cache[idx] = synthesize(client, response)
            except Exception:
                pass

        st.rerun()
