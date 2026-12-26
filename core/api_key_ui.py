"""Session-only credentials for the Streamlit demo."""
import streamlit as st

_KEY = "_visitor_api_key_v2"
_INPUT = "_visitor_api_key_input"


def _save_key():
    value = st.session_state.get(_INPUT, "").strip()
    if value:
        st.session_state[_KEY] = value


def _clear_key():
    st.session_state.pop(_KEY, None)
    st.session_state.pop(_INPUT, None)


def require_visitor_key():
    # Discard credentials saved by the old implementation on existing sessions.
    st.session_state.pop("user_api_key", None)
    with st.sidebar:
        st.markdown("### 🔑 API Settings")
        if st.session_state.get(_KEY):
            st.success("✅ API Key is set for this session")
            st.button("Clear / Change API Key", on_click=_clear_key)
        else:
            with st.form("visitor_api_key", clear_on_submit=True):
                st.text_input("Enter OpenAI API Key", type="password", key=_INPUT)
                st.form_submit_button("Set API Key", on_click=_save_key)
    if not st.session_state.get(_KEY):
        st.warning("🔑 Please set your OpenAI API Key in the sidebar to continue")
        st.stop()
    return st.session_state[_KEY]
