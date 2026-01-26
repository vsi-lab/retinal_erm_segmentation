import streamlit as st
import os
import time

st.set_page_config(page_title="File Browser", page_icon="📂", layout="wide")

st.title("📂 File Browser")

# Start at project root
ROOT_DIR = os.getcwd()

# Session state to track current path
if "current_path" not in st.session_state:
    st.session_state.current_path = ROOT_DIR

current_path = st.session_state.current_path

# Navigation header
col1, col2 = st.columns([3, 1])
with col1:
    st.markdown(f"**Current Path:** `{current_path}`")
with col2:
    if st.button("⬆️ Up Level"):
        parent = os.path.dirname(current_path)
        if os.path.commonpath([parent, ROOT_DIR]) == ROOT_DIR: # Don't go above root
             st.session_state.current_path = parent
             st.rerun()

# List Contents
try:
    items = os.listdir(current_path)
    # Sort: Directories first, then files
    items.sort(key=lambda x: (not os.path.isdir(os.path.join(current_path, x)), x.lower()))
    
    header = st.columns([1, 4, 2])
    header[0].write("**Type**")
    header[1].write("**Name**")
    header[2].write("**Size (KB)**")
    st.divider()

    for item in items:
        full_path = os.path.join(current_path, item)
        is_dir = os.path.isdir(full_path)
        
        cols = st.columns([1, 4, 2])
        
        # Icon
        cols[0].write("📁" if is_dir else "📄")
        
        # Name (Clickable for dirs)
        if is_dir:
            if cols[1].button(item, key=full_path):
                st.session_state.current_path = full_path
                st.rerun()
        else:
            cols[1].write(item)
            
        # Size
        if not is_dir:
            try:
                size_kb = os.path.getsize(full_path) / 1024
                cols[2].write(f"{size_kb:.1f}")
            except:
                cols[2].write("-")
        else:
            cols[2].write("-")
            
except Exception as e:
    st.error(f"Error accessing path: {e}")
