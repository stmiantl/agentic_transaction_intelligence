"""Raw transaction data browser -- View Data workspace.

Paginated, server-side sliced table with optional lightweight filters.
No LLM calls. Uses the cached transaction repository singleton.
"""

import streamlit as st

from frontend.styles.theme import COLORS

PAGE_SIZE = 1000


def render_data_browser():
    """Render the paginated transaction data browser."""
    from src.transactions.repository import get_transaction_repository

    repo = get_transaction_repository()
    df = repo.transactions
    total_rows = len(df)

    # Header
    st.markdown(
        "<p style='font-size:1.1rem; font-weight:700; color:#1B2A4A; "
        "margin-bottom:0;'>View Data</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<p style='font-size:0.75rem; color:{COLORS['text_muted']}; "
        f"margin-top:0;'>IBM AML Transaction Dataset &middot; "
        f"{total_rows:,} rows &middot; {len(df.columns)} columns</p>",
        unsafe_allow_html=True,
    )

    # Filters
    f1, f2, f3 = st.columns([2, 1, 1])

    with f1:
        account_search = st.text_input(
            "Search Account",
            placeholder="Exact account ID",
            label_visibility="collapsed",
            key="data_account_search",
        )

    with f2:
        laundering_filter = st.selectbox(
            "Laundering",
            ["All", "Normal", "Laundering"],
            key="data_laundering_filter",
        )

    with f3:
        format_options = ["All Formats"] + sorted(
            df["Payment_Format"].unique().tolist()
        )
        format_filter = st.selectbox(
            "Payment Format",
            format_options,
            key="data_format_filter",
        )

    # Apply filters (vectorized, fast)
    current_filters = (account_search, laundering_filter, format_filter)
    if st.session_state.get("data_last_filters") != current_filters:
        st.session_state.data_page = 0
        st.session_state.data_last_filters = current_filters

    mask = None

    if account_search:
        acct_mask = (
            df["From_Account"].eq(account_search)
            | df["To_Account"].eq(account_search)
        )
        mask = acct_mask if mask is None else mask & acct_mask

    if laundering_filter == "Normal":
        lm = df["Is_Laundering"].eq(0)
        mask = lm if mask is None else mask & lm
    elif laundering_filter == "Laundering":
        lm = df["Is_Laundering"].eq(1)
        mask = lm if mask is None else mask & lm

    if format_filter != "All Formats":
        fm = df["Payment_Format"].eq(format_filter)
        mask = fm if mask is None else mask & fm

    if mask is not None:
        filtered = df.loc[mask]
    else:
        filtered = df

    filtered_rows = len(filtered)

    # Pagination
    if "data_page" not in st.session_state:
        st.session_state.data_page = 0

    page = st.session_state.data_page
    max_page = max(0, (filtered_rows - 1) // PAGE_SIZE)
    page = min(page, max_page)

    start = page * PAGE_SIZE
    end = min(start + PAGE_SIZE, filtered_rows)

    # Row range info
    if filtered_rows == 0:
        st.caption("No matching rows.")
        return

    showing_text = f"Showing {start + 1:,}–{end:,} of {filtered_rows:,}"
    if filtered_rows != total_rows:
        showing_text += f" (filtered from {total_rows:,})"

    st.caption(showing_text)

    # Table
    page_df = filtered.iloc[start:end]

    st.dataframe(
        page_df,
        use_container_width=True,
        height=550,
        column_config={
            "Timestamp": st.column_config.DatetimeColumn(
                "Timestamp", format="YYYY-MM-DD HH:mm",
            ),
            "Amount_Paid": st.column_config.NumberColumn(
                "Amount Paid", format="%.2f",
            ),
            "Amount_Received": st.column_config.NumberColumn(
                "Amount Received", format="%.2f",
            ),
            "Is_Laundering": st.column_config.NumberColumn(
                "Laundering", format="%d",
            ),
        },
    )

    # Navigation
    nav_left, nav_center, nav_right = st.columns([1, 2, 1])

    with nav_left:
        if st.button(
            "Previous",
            icon=":material/chevron_left:",
            disabled=page == 0,
            use_container_width=True,
            key="data_prev",
        ):
            st.session_state.data_page = page - 1
            st.rerun()

    with nav_center:
        st.markdown(
            f"<p style='text-align:center; font-size:0.78rem; "
            f"color:{COLORS['text_muted']}; margin-top:0.4rem;'>"
            f"Page {page + 1} of {max_page + 1}</p>",
            unsafe_allow_html=True,
        )

    with nav_right:
        if st.button(
            "Next",
            icon=":material/chevron_right:",
            disabled=page >= max_page,
            use_container_width=True,
            key="data_next",
        ):
            st.session_state.data_page = page + 1
            st.rerun()
