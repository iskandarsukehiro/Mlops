import json
import operator

# 1. Exactly the provided JSON rules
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
        """Evaluates an applicant's dictionary of facts against the rule base."""
        for rule in self.rules:
            rule_matched = True
            
            for condition in rule["conditions"]:
                attribute, op_str, target_value = condition
                
                # If applicant is missing a required fact, this rule fails
                if attribute not in applicant_data:
                    rule_matched = False
                    break
                
                applicant_value = applicant_data[attribute]
                comparison_func = self.ops.get(op_str)
                
                # Evaluate the condition (e.g., operator.ge(3.8, 3.7))
                if not comparison_func(applicant_value, target_value):
                    rule_matched = False
                    break
                    
            if rule_matched:
                # Return the action of the highest-priority matched rule
                return {
                    "Applicant_ID": applicant_data.get("id", "Unknown"),
                    "Matched_Rule": rule["name"],
                    "Decision": rule["action"]["decision"],
                    "Reason": rule["action"]["reason"]
                }
                
        # Default fallback if no rules trigger
        return {
            "Applicant_ID": applicant_data.get("id", "Unknown"),
            "Matched_Rule": "None",
            "Decision": "NO_MATCH",
            "Reason": "Does not meet any specific criteria."
        }

# --- Implementation Example ---
if __name__ == "__main__":
    system = ScholarshipExpertSystem(RULE_SET_JSON)
    
    # Simulating a database of applicant records
    applicants = [
        {
            "id": "APP-001", 
            "cgpa": 3.8, 
            "co_curricular_score": 85, 
            "family_income": 5000, 
            "disciplinary_actions": 0
        },
        {
            "id": "APP-002", 
            "cgpa": 2.2, 
            "co_curricular_score": 90, 
            "family_income": 3000, 
            "disciplinary_actions": 0
        },
        {
            "id": "APP-003", 
            "cgpa": 3.9, 
            "co_curricular_score": 90, 
            "family_income": 2000, 
            "disciplinary_actions": 2
        },
        {
            "id": "APP-004", 
            "cgpa": 2.8, 
            "co_curricular_score": 55, 
            "family_income": 3500, 
            "disciplinary_actions": 0
        }
    ]
    
    # Run the engine for each applicant
    for app in applicants:
        result = system.evaluate(app)
        print(json.dumps(result, indent=2))