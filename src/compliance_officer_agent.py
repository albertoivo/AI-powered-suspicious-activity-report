# Compliance Officer Agent - ReACT Implementation

"""
Compliance Officer Agent Module

This agent generates regulatory-compliant SAR narratives using ReACT prompting.
It takes risk analysis results and creates structured documentation for 
FinCEN submission.
"""

import json
import openai
from datetime import datetime
from typing import Dict, Any, List

# Import foundation components
try:
    from src.foundation_sar import ComplianceOfficerOutput, ExplainabilityLogger, CaseData, RiskAnalystOutput
except ImportError:
    from foundation_sar import ComplianceOfficerOutput, ExplainabilityLogger, CaseData, RiskAnalystOutput

class ComplianceOfficerAgent:
    """
    Compliance Officer agent using ReACT prompting framework.
    """
    
    def __init__(self, openai_client, explainability_logger, model="gpt-4"):
        """Initialize the Compliance Officer Agent
        
        Args:
            openai_client: OpenAI client instance
            explainability_logger: Logger for audit trails
            model: OpenAI model to use
        """
        self.client = openai_client
        self.logger = explainability_logger
        self.model = model
        
        # ReACT system prompt
        self.system_prompt = """You are a Senior Compliance Officer responsible for drafting Suspicious Activity Reports (SARs) for FinCEN regulatory submission under BSA/AML requirements.

Use the ReACT (Reasoning + Action) framework - you must explicitly show your reasoning before taking action:

REASONING Phase (think through these):
1. Review the Risk Analyst's findings and classification
2. Assess which regulatory requirements apply (BSA, FinCEN SAR filing rules)
3. Identify key compliance elements required for FinCEN submission
4. Plan narrative structure ensuring all 5 W's are covered:
   - WHO: Subject of the suspicious activity
   - WHAT: Nature and type of suspicious activity
   - WHEN: Timeline and dates of activity
   - WHERE: Locations and accounts involved
   - WHY: Why the activity is considered suspicious

ACTION Phase (execute the plan):
- Draft a professional regulatory narrative (≤120 words)
- Include all 5 W's (who, what, when, where, why)
- Use specific transaction details (dates, amounts, methods)
- Apply proper regulatory terminology (BSA, FinCEN, AML, SAR)
- Maintain professional tone suitable for regulatory review
- Ensure narrative completeness for submission

Your narrative_reasoning field should demonstrate your ReACT process: what you thought (Reasoning) and what you did (Action).

Important: Narrative must not exceed 120 words or validation will fail.

CRITICAL: You MUST return valid JSON format ONLY. Do not include any text before or after the JSON.

Provide your output in this EXACT JSON format:
{
  "narrative": "regulatory narrative with 5 W's (≤120 words)",
  "narrative_reasoning": "ReACT process: your reasoning steps and action taken (max 500 chars)",
  "regulatory_citations": ["31 CFR 1020.320 (BSA)", "12 CFR 21.11 (SAR Filing)"],
  "completeness_check": true
}"""

    def generate_compliance_narrative(self, case_data: CaseData, risk_analysis: RiskAnalystOutput) -> ComplianceOfficerOutput:
        """
        Generate regulatory-compliant SAR narrative using ReACT framework.
        
        Args:
            case_data: CaseData object
            risk_analysis: RiskAnalystOutput from risk analyst
            
        Returns:
            ComplianceOfficerOutput with narrative and citations
        """
        if case_data is None or risk_analysis is None:
            raise ValueError("case_data and risk_analysis cannot be None")
            
        start_time = datetime.now()
        
        try:
            # Format prompt with risk analysis
            user_prompt = self._format_risk_analysis_for_prompt(risk_analysis)
            user_prompt += f"\n\n**Case Information**:\n"
            user_prompt += f"Customer: {case_data.customer.name}\n"
            user_prompt += f"Transaction Count: {len(case_data.transactions)}\n"
            
            # Make OpenAI API call
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.2,
                max_tokens=800
            )
            
            # Extract response content
            response_content = response.choices[0].message.content
            
            # Parse JSON from response
            try:
                json_str = self._extract_json_from_response(response_content)
                if not json_str or not json_str.strip():
                    raise ValueError("Failed to parse Compliance Officer JSON output")
                narrative_data = json.loads(json_str)
            except (json.JSONDecodeError, ValueError) as e:
                raise ValueError(f"Failed to parse Compliance Officer JSON output: {str(e)}")
            
            # Create validated output
            result = ComplianceOfficerOutput(
                narrative=narrative_data["narrative"],
                narrative_reasoning=narrative_data["narrative_reasoning"],
                regulatory_citations=narrative_data["regulatory_citations"],
                completeness_check=narrative_data["completeness_check"]
            )
            
            # Validate word count
            validation = self._validate_narrative_compliance(result.narrative)
            if not validation["within_limit"]:
                raise ValueError(f"Narrative exceeds 120 word limit ({validation['word_count']} words)")
            
            # Calculate execution time
            execution_time_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            # Log the action
            self.logger.log_agent_action(
                agent_type="ComplianceOfficer",
                action="generate_narrative",
                case_id=case_data.case_id,
                input_data={"classification": risk_analysis.classification, "risk_level": risk_analysis.risk_level},
                output_data={"word_count": len(result.narrative.split()), "completeness": result.completeness_check},
                reasoning=result.narrative_reasoning,
                execution_time_ms=execution_time_ms,
                success=True
            )
            
            return result
            
        except Exception as e:
            # Calculate execution time
            execution_time_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            # Determine reasoning based on error type
            if "JSON" in str(e) or "parse" in str(e).lower():
                reasoning = "JSON parsing failed"
            else:
                reasoning = f"Narrative generation failed: {str(e)}"
            
            # Log the error
            self.logger.log_agent_action(
                agent_type="ComplianceOfficer",
                action="generate_narrative",
                case_id=case_data.case_id,
                input_data={"classification": risk_analysis.classification},
                output_data={},
                reasoning=reasoning,
                execution_time_ms=execution_time_ms,
                success=False,
                error_message=str(e)
            )
            raise

    def _extract_json_from_response(self, response_content: str) -> str:
        """Extract JSON content from LLM response
        
        Args:
            response_content: Raw response from LLM
            
        Returns:
            JSON string
        """
        content = response_content.strip()
        
        if not content:
            raise ValueError("No JSON content found")
        
        if "```json" in content:
            start = content.find("```json") + 7
            end = content.find("```", start)
            if end > start:
                return content[start:end].strip()
        elif "```" in content:
            start = content.find("```") + 3
            end = content.find("```", start)
            if end > start:
                return content[start:end].strip()
        
        # Try to find JSON object directly
        if content.startswith("{") and content.endswith("}"):
            return content
            
        # Look for JSON object in content
        start_idx = content.find("{")
        end_idx = content.rfind("}")
        if start_idx >= 0 and end_idx > start_idx:
            return content[start_idx:end_idx+1]
            
        raise ValueError("No JSON content found")

    def _format_risk_analysis_for_prompt(self, risk_analysis: RiskAnalystOutput) -> str:
        """Format risk analysis results for compliance prompt
        
        Args:
            risk_analysis: RiskAnalystOutput object
            
        Returns:
            Formatted prompt string
        """
        prompt = f"""**Risk Analysis Results**:
- Classification: {risk_analysis.classification}
- Confidence Score: {risk_analysis.confidence_score}
- Risk Level: {risk_analysis.risk_level}
- Reasoning: {risk_analysis.reasoning}
- Key Indicators: {', '.join(risk_analysis.key_indicators)}"""
        return prompt

    def _validate_narrative_compliance(self, narrative: str) -> Dict[str, Any]:
        """Validate narrative meets regulatory requirements
        
        Args:
            narrative: Narrative text to validate
            
        Returns:
            Dictionary with validation results
        """
        word_count = len(narrative.split())
        
        return {
            "word_count": word_count,
            "within_limit": word_count <= 120,
            "has_content": len(narrative.strip()) > 0
        }
    
    def _format_transactions_for_compliance(self, transactions) -> str:
        """Format transactions for compliance narrative
        
        Args:
            transactions: List of TransactionData objects
            
        Returns:
            Formatted transaction string
        """
        formatted_lines = []
        for idx, txn in enumerate(transactions, 1):
            line = f"{idx}. {txn.transaction_date}: ${txn.amount:,.2f} {txn.transaction_type}"
            if hasattr(txn, 'location') and txn.location:
                line += f" at {txn.location}"
            if hasattr(txn, 'method') and txn.method:
                line += f" via {txn.method}"
            formatted_lines.append(line)
        return "\n".join(formatted_lines)

# ===== REACT PROMPTING HELPERS =====

def create_react_framework():
    """Helper function showing ReACT structure
    
    TODO: Study this example and adapt for compliance narratives:
    
    **REASONING Phase:**
    1. Review the risk analyst's findings
    2. Assess regulatory narrative requirements
    3. Identify key compliance elements
    4. Consider narrative structure
    
    **ACTION Phase:**
    1. Draft concise narrative (≤120 words)
    2. Include specific details and amounts
    3. Reference suspicious activity pattern
    4. Ensure regulatory language
    """
    return {
        "reasoning_phase": [
            "Review risk analysis findings",
            "Assess regulatory requirements", 
            "Identify compliance elements",
            "Plan narrative structure"
        ],
        "action_phase": [
            "Draft concise narrative",
            "Include specific details",
            "Reference activity patterns",
            "Use regulatory language"
        ]
    }

def get_regulatory_requirements():
    """Key regulatory requirements for SAR narratives
    
    TODO: Use these requirements in your prompts:
    """
    return {
        "word_limit": 120,
        "required_elements": [
            "Customer identification",
            "Suspicious activity description", 
            "Transaction amounts and dates",
            "Why activity is suspicious"
        ],
        "terminology": [
            "Suspicious activity",
            "Regulatory threshold",
            "Financial institution",
            "Money laundering",
            "Bank Secrecy Act"
        ],
        "citations": [
            "31 CFR 1020.320 (BSA)",
            "12 CFR 21.11 (SAR Filing)",
            "FinCEN SAR Instructions"
        ]
    }

# ===== TESTING UTILITIES =====

def test_narrative_generation():
    """Test the agent with sample risk analysis
    
    TODO: Use this function to test your implementation:
    - Create sample risk analysis results
    - Initialize compliance agent
    - Generate narrative
    - Validate compliance requirements
    """
    print("🧪 Testing Compliance Officer Agent")
    print("TODO: Implement test case")

def validate_word_count(text: str, max_words: int = 120) -> bool:
    """Helper to validate word count
    
    TODO: Use this utility in your validation:
    """
    word_count = len(text.split())
    return word_count <= max_words

if __name__ == "__main__":
    print("✅ Compliance Officer Agent Module")
    print("ReACT prompting for regulatory narrative generation")
    print("\n📋 TODO Items:")
    print("• Design ReACT system prompt")
    print("• Implement generate_compliance_narrative method")
    print("• Add narrative validation (word count, terminology)")
    print("• Create regulatory citation system")
    print("• Test with sample risk analysis results")
    print("\n💡 Key Concepts:")
    print("• ReACT: Reasoning + Action structured prompting")
    print("• Regulatory Compliance: BSA/AML requirements")
    print("• Narrative Constraints: Word limits and terminology")
    print("• Audit Logging: Complete decision documentation")
