import json
import operator
import streamlit as st

# Exactly the provided JSON rules
RULE_SET_JSON = """
[
 {
 "name": "Top merit candidate",
 "priority": 100,
 "conditions": [
 ["cgpa", ">=", 3.7],
 ["co_curricular_score", ">=", 80],
 ["family_income", "<=", 8000],
 ["disciplinary_actions", "==", 0]
 ],
 "action": {
 "decision": "AWARD_FULL",
 "reason": "Excellent academic & co-curricular performance, with acceptable need"
 }
 },
 {
 "name": "Good candidate - partial scholarship",
 "priority": 80,
 "conditions": [
 ["cgpa", ">=", 3.3],
 ["co_curricular_score", ">=", 60],
 ["family_income", "<=", 12000],
 ["disciplinary_actions", "<=", 1]
 ],
 "action": {
 "decision": "AWARD_PARTIAL",
 "reason": "Good academic & involvement record with moderate need"
 }
 },
 {
 "name": "Need-based review",
 "priority": 70,
 "conditions": [
 ["cgpa", ">=", 2.5],
 ["family_income", "<=", 4000]
 ],
 "action": {
 "decision": "REVIEW",
 "reason": "High need but borderline academic score"
 }
 },
 {
 "name": "Low CGPA – not eligible",
 "priority": 95,
 "conditions": [
 ["cgpa", "<", 2.5]
 ],
 "action": {
 "decision": "REJECT",
 "reason": "CGPA below minimum scholarship requirement"
 }
 },
 {
 "name": "Serious disciplinary record",
 "priority": 90,
 "conditions": [
 ["disciplinary_actions", ">=", 2]
 ],
 "action": {
 "decision": "REJECT",
 "reason": "Too many disciplinary records"
 }
 }
]
"""

class ScholarshipExpertSystem:
    def __init__(self, rules_json):
        self.rules = json.loads(rules_json)
        # Sort rules by priority descending (highest priority rules are evaluated first)
        self.rules.sort(key=lambda r: r.get("priority", 0), reverse=True)
        
        # Map string operators from the JSON to Python operator functions
        self.ops = {
            ">=": operator.ge,
            "<=": operator.le,
            "==": operator.eq,
            "<": operator.lt,
            ">": operator.gt
        }

    def evaluate(self, applicant_data):
        for rule in self.rules:
            rule_matched = True
            
            for condition in rule["conditions"]:
                attribute, op_str, target_value = condition
                
                if attribute not in applicant_data:
                    rule_matched = False
                    break
                
                applicant_value = applicant_data[attribute]
                comparison_func = self.ops.get(op_str)
                
                if not comparison_func(applicant_value, target_value):
                    rule_matched = False
                    break
                    
            if rule_matched:
                return {
                    "Matched_Rule": rule["name"],
                    "Decision": rule["action"]["decision"],
                    "Reason": rule["action"]["reason"]
                }
                
        return {
            "Matched_Rule": "None",
            "Decision": "NO_MATCH",
            "Reason": "Does not meet any specific criteria."
        }

# --- Streamlit UI ---
st.set_page_config(page_title="Scholarship Advisory System", layout="centered")

st.title("🎓 Scholarship Advisory Expert System")
st.markdown("Enter the applicant's details below to evaluate their scholarship eligibility based on the rule-based knowledge system.")

# Input fields
with st.form("applicant_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        app_id = st.text_input("Applicant ID", value="APP-001")
        cgpa = st.number_input("Cumulative GPA (CGPA)", min_value=0.0, max_value=4.0, value=3.5, step=0.01)
        income = st.number_input("Monthly Family Income (RM)", min_value=0, value=5000, step=100)
        
    with col2:
        co_curricular = st.number_input("Co-curricular Score (0-100)", min_value=0, max_value=100, value=75, step=1)
        disciplinary = st.number_input("Number of Disciplinary Actions", min_value=0, value=0, step=1)
        
    submitted = st.form_submit_button("Evaluate Applicant")

if submitted:
    # Build the fact dictionary
    applicant_data = {
        "cgpa": cgpa,
        "co_curricular_score": co_curricular,
        "family_income": income,
        "disciplinary_actions": disciplinary
    }
    
    # Initialize engine and evaluate
    system = ScholarshipExpertSystem(RULE_SET_JSON)
    result = system.evaluate(applicant_data)
    
    # Display Results
    st.divider()
    st.subheader(f"Results for {app_id}")
    
    decision = result["Decision"]
    if decision == "AWARD_FULL":
        st.success(f"**Decision:** {decision}")
    elif decision == "AWARD_PARTIAL":
        st.info(f"**Decision:** {decision}")
    elif decision == "REVIEW":
        st.warning(f"**Decision:** {decision}")
    else:
        st.error(f"**Decision:** {decision}")
        
    st.write(f"**Matched Rule:** {result['Matched_Rule']}")
    st.write(f"**Reasoning:** {result['Reason']}")
    
    with st.expander("View Raw JSON Output"):
        result["Applicant_ID"] = app_id
        st.json(result)