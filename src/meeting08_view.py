"""Meeting Eight development results for the research dashboard."""

import pandas as pd
import streamlit as st


def render_meeting08():
    st.markdown("""<div style="padding:1.8rem 2rem;background:#fce281;border-radius:20px;color:#252014"><div style="font-weight:700;letter-spacing:.11em">GW PRAXIS · ADVISOR REVIEW · V1</div><h1 style="margin:.2em 0">FinIntel AI | Meeting Eight</h1><div>Five advisor items, with results and source notebooks.</div></div>""",unsafe_allow_html=True)
    st.caption("Development evidence only · Final independent test unopened")
    def table(headers, rows):
        st.dataframe(pd.DataFrame(rows, columns=headers),hide_index=True, use_container_width=True)
    tabs=st.tabs(["01 · Generalization","02 · OCR","03 · Fiscal year","04 · Power","05 · PCA"])
    with tabs[0]:
        st.subheader("Two learned selectors improved exact-cell selection")
        table(["Panel","Frozen raw C / D","Learned C / D","Two-rule control C / D"],[["New8","6/32 · 6/32","22/32 · 24/32","24/32 · 24/32"],["Fresh8","7/32 · 9/32","30/32 · 30/32","32/32 · 32/32"]])
        st.info("The learned pipeline selects the row, then the fiscal period. Frozen Pairwise heads; no manual override.")
        with st.expander("Eight steps and development checks"):
            table(["Step","Work"],[[1,"Four issuer-disjoint folds: 21 train and 7 evaluate per fold; 378 questions."],[2,"Ordinary C 220/D 210; regularized C 210/D 157 out of 378."],[3,"Pairwise score-mined negatives: C 219→219; D 206→212."],[4,"Column-only errors: C 93, D 104; row-only: C 44, D 45; both: C 21, D 19."],[5,"Fresh8 row-locked filing rule: C 7→22; D 9→26."],[6,"Balanced 92: C 41→77; D 48→79."],[7,"New8 relative-year selector: C 9→18; D 8→16."],[8,"Freeze both learned candidates for later evaluation."]])
    with tabs[1]:
        st.subheader("OCR geometry linked more values to the correct year")
        table(["Development panel","OCR + geometry","OCR + Table Transformer"],[["Primary · 10 tables","551/663","494/663"],["Secondary · 4 tables","295/300","243/300"]])
        st.info("Same OCR text in both methods. On the primary panel, geometry left 96 OCR matches unlinked and Table Transformer left 153 unlinked.")
        st.caption("These are fiscal-year linkage counts, not evidence for H1 or H2.")
    with tabs[2]:
        st.subheader("Filing dates repaired the fiscal-year filter")
        table(["Fresh8 · 32 questions","Model C","Model D"],[["Raw","7/32","9/32"],["Calendar-year rule","16/32","20/32"],["Filing-based rule","22/32","26/32"]])
        st.info("Historical Validation96: the fix restored 14 eligible Home Depot cells. D ranked 11 of them first; its overall result went from 62 raw to 73 with the old rule to 84 with the fix.")
    with tabs[3]:
        st.subheader("The target difference drives sample size")
        table(["Scenario · 24 questions per issuer","Power with 144 issuers","Issuers for 80% power"],[["5 pp, one test","74.7%","165"],["5 pp, correction for three tests","59.1%","219"],["3 pp, one test","34.9%","459"]])
        st.warning("These are planning scenarios, not a confirmed company roster.")
    with tabs[4]:
        st.subheader("PCA measures visual compression on held-out issuers")
        pca=pd.DataFrame({"Components":[2,8,16],"Retained embedding energy (%)":[27.9,51.7,58.8]}).set_index("Components")
        st.bar_chart(pca,color="#c78700")
        table(["Components","Held-out embedding energy retained"],[[2,"27.9%"],[8,"51.7%"],[16,"58.8%"]])
        st.caption("Only the 28 development issuers in the 36-company pilot were used. Retained embedding energy is not extraction accuracy.")

