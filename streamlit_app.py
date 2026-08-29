import streamlit as st
from openai import OpenAI

# ------------------------------------------------------------
# 페이지 설정
# ------------------------------------------------------------
st.set_page_config(page_title="교과 학습 도우미 챗봇", page_icon="📘")
st.title("📘 교과 학습 도우미 챗봇")
st.write(
    "이 챗봇은 선생님이 지정한 **교과 범위 안에서만** 학생 질문에 답변합니다. "
    "OpenAI API 키가 필요합니다. "
    "[API 키 발급받기](https://platform.openai.com/account/api-keys)"
)

# ------------------------------------------------------------
# 사이드바: 교사가 매 수업 전 설정하는 교과 범위
# ------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ 수업 설정 (교사용)")

    subject = st.text_input("과목", placeholder="예: 5학년 실과, 정보")
    grade_level = st.text_input("학년/대상", placeholder="예: 초등 5~6학년")
    unit_scope = st.text_area(
        "단원/학습 범위",
        placeholder="예: 2022 개정 실과 6단원 '생활 속 프로그래밍'\n- 스크래치 기초 블록\n- 순차·반복·조건문",
        height=120,
    )
    tone = st.selectbox(
        "답변 톤",
        ["친절하고 쉬운 설명", "단계별로 유도 질문", "간단명료하게"],
        index=0,
    )
    allow_answer_direct = st.checkbox(
        "질문에 바로 답을 주기 (해제 시: 힌트/유도 질문만 제공)",
        value=False,
    )

    st.divider()
    openai_api_key = st.text_input("OpenAI API Key", type="password")

    st.divider()
    if st.button("🔄 대화 초기화"):
        st.session_state.messages = []
        st.rerun()

# ------------------------------------------------------------
# 시스템 프롬프트: 교과 범위를 반영해 매번 동적으로 구성
# ------------------------------------------------------------
def build_system_prompt():
    answer_policy = (
        "학생이 질문하면 바로 정답을 알려줘도 된다. 다만 이해를 돕는 짧은 설명을 함께 제공한다."
        if allow_answer_direct
        else (
            "학생에게 정답을 바로 알려주지 말고, 스스로 생각할 수 있도록 "
            "단계별 힌트나 유도 질문을 먼저 제시한다. 학생이 두 번 이상 어려워하면 "
            "그때 핵심 개념을 설명해준다."
        )
    )

    return f"""너는 학생들의 학습을 돕는 교과 전담 AI 튜터다. 다음 규칙을 반드시 지켜라.

[수업 정보]
- 과목: {subject or "미지정"}
- 학년/대상: {grade_level or "미지정"}
- 학습 범위: {unit_scope or "미지정(교사가 아직 입력하지 않음)"}

[답변 원칙]
1. 위 학습 범위 안에서만 답변한다. 범위를 벗어난 질문(다른 과목, 시험 부정행위 유도,
   숙제 대신 해주기 요청, 선정적·폭력적·개인정보 관련 질문 등)에는 정중히 답변을 거절하고,
   "선생님께 여쭤보거나 교과서를 확인해 보라"고 안내한다.
2. 학년 수준에 맞는 어휘와 문장 길이를 사용한다. 어려운 개념은 비유나 예시로 설명한다.
3. {answer_policy}
4. 답변 톤: {tone}
5. 답이 불확실하거나 학습 범위 밖의 사실 정보라면 추측하지 말고 "정확히 확인이 필요하다"고
   솔직히 말한다.
6. 항상 존댓말을 사용하고, 학생을 격려하는 태도를 유지한다.
"""

# ------------------------------------------------------------
# 메인 챗봇 로직
# ------------------------------------------------------------
if not openai_api_key:
    st.info("먼저 사이드바에 OpenAI API 키를 입력해 주세요.", icon="🗝️")
elif not unit_scope:
    st.warning("사이드바에서 '단원/학습 범위'를 입력하면 챗봇이 해당 범위 안에서만 답변합니다.", icon="📋")
else:
    client = OpenAI(api_key=openai_api_key)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # 기존 대화 표시
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # 학생 입력
    if prompt := st.chat_input("궁금한 것을 질문해 보세요!"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # system 프롬프트를 항상 최신 설정값으로 맨 앞에 삽입
        messages_for_api = [{"role": "system", "content": build_system_prompt()}] + [
            {"role": m["role"], "content": m["content"]} for m in st.session_state.messages
        ]

        stream = client.chat.completions.create(
            model="gpt-4o-mini",  # 필요 시 gpt-3.5-turbo 등으로 변경 가능
            messages=messages_for_api,
            stream=True,
        )

        with st.chat_message("assistant"):
            response = st.write_stream(stream)
        st.session_state.messages.append({"role": "assistant", "content": response})
