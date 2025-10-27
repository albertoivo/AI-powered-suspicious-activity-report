# Risk Analyst Agent - Chain-of-Thought Implementation

"""
Risk Analyst Agent Module

This agent performs suspicious activity classification using Chain-of-Thought reasoning.
It analyzes customer profiles, account behavior, and transaction patterns to identify
potential financial crimes.
"""

import json
import openai
from datetime import datetime
from typing import Dict, Any, List

# Import foundation components
try:
    from src.foundation_sar import RiskAnalystOutput, ExplainabilityLogger, CaseData
except ImportError:
    from foundation_sar import RiskAnalystOutput, ExplainabilityLogger, CaseData

class RiskAnalystAgent:
    """
    Risk Analyst agent using Chain-of-Thought reasoning.
    
    Analyzes suspicious activity patterns using systematic step-by-step reasoning
    and returns structured classification results.
    """
    
    def __init__(self, openai_client, explainability_logger, model="gpt-4"):
        """Initialize the Risk Analyst Agent
        
        Args:
            openai_client: OpenAI client instance
            explainability_logger: Logger for audit trails
            model: OpenAI model to use
        """
        self.client = openai_client
        self.logger = explainability_logger
        self.model = model
        
        # Chain-of-Thought system prompt
        self.system_prompt = """You are an expert financial crimes analyst specializing in Anti-Money Laundering (AML) and fraud detection.

Use Chain-of-Thought reasoning to analyze suspicious activities. Think step-by-step:

ANALYSIS STEPS:
1. CUSTOMER PROFILE: Examine customer background, risk rating, and behavioral patterns
2. TRANSACTION PATTERNS: Analyze amounts, frequencies, counterparties, and geographic locations
3. RED FLAGS: Identify specific suspicious indicators (structuring, unusual activity, sanctions exposure)
4. CLASSIFICATION: Determine the primary suspicious activity type based on evidence
5. RISK ASSESSMENT: Evaluate severity and assign confidence score

Your analysis MUST follow these steps sequentially and show your reasoning at each stage.

CLASSIFICATION CATEGORIES:
- Structuring: Transactions designed to avoid reporting thresholds (e.g., multiple deposits just under $10,000)
- Sanctions: Involvement with sanctioned countries, entities, or individuals
- Fraud: Deceptive practices, account takeover, identity theft
- Money_Laundering: Suspicious fund movements indicating criminal proceeds
- Other: Suspicious activity not fitting primary categories

RISK LEVELS:
- Critical: Immediate threat, strong evidence of financial crime
- High: Significant red flags, likely criminal activity
- Medium: Notable concerns requiring investigation
- Low: Minor anomalies, low probability of crime

CRITICAL: Choose ONLY ONE classification from: Structuring, Sanctions, Fraud, Money_Laundering, or Other

OUTPUT REQUIREMENTS:
- classification: One of [Structuring, Sanctions, Fraud, Money_Laundering, Other]
- confidence_score: Float 0.0-1.0 indicating certainty
- risk_level: One of [Low, Medium, High, Critical]
- reasoning: Your step-by-step Chain-of-Thought analysis showing each reasoning stage
- key_indicators: List of specific red flags identified

Show your complete reasoning process in the 'reasoning' field.

Provide your analysis in JSON format:
{
  "classification": "ONE OF: Structuring, Sanctions, Fraud, Money_Laundering, Other",
  "confidence_score": 0.0-1.0,
  "reasoning": "step-by-step Chain-of-Thought analysis (max 500 chars)",
  "key_indicators": ["indicator1", "indicator2", ...],
  "risk_level": "ONE OF: Low, Medium, High, Critical"
}"""

    def analyze_case(self, case_data: CaseData) -> RiskAnalystOutput:
        """
        Perform risk analysis on a case using Chain-of-Thought reasoning.
        
        Args:
            case_data: CaseData object with customer, accounts, and transactions
            
        Returns:
            RiskAnalystOutput with classification and risk assessment
        """
        if case_data is None:
            raise ValueError("case_data cannot be None")
            
        start_time = datetime.now()
        
        try:
            # Format case data for prompt
            user_prompt = self._format_case_for_prompt(case_data)
            
            # Make OpenAI API call
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,  # Lower temperature for more consistent analysis
                max_tokens=1000
            )
            
            # Extract response content
            response_content = response.choices[0].message.content
            
            # Parse JSON from response
            try:
                json_str = self._extract_json_from_response(response_content)
                if not json_str or not json_str.strip():
                    raise ValueError("Failed to parse Risk Analyst JSON output")
                analysis_data = json.loads(json_str)
            except (json.JSONDecodeError, ValueError) as e:
                raise ValueError(f"Failed to parse Risk Analyst JSON output: {str(e)}")
            
            # Create validated output
            result = RiskAnalystOutput(
                classification=analysis_data["classification"],
                confidence_score=analysis_data["confidence_score"],
                reasoning=analysis_data["reasoning"],
                key_indicators=analysis_data["key_indicators"],
                risk_level=analysis_data["risk_level"]
            )
            
            # Calculate execution time
            execution_time_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            # Log the analysis
            self.logger.log_agent_action(
                agent_type="RiskAnalyst",
                action="analyze_case",
                case_id=case_data.case_id,
                input_data={"case_id": case_data.case_id, "customer": case_data.customer.name},
                output_data={
                    "classification": result.classification,
                    "confidence_score": result.confidence_score,
                    "risk_level": result.risk_level
                },
                reasoning=result.reasoning,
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
                reasoning = f"Analysis failed: {str(e)}"
            
            # Log the error
            self.logger.log_agent_action(
                agent_type="RiskAnalyst",
                action="analyze_case",
                case_id=case_data.case_id,
                input_data={"case_id": case_data.case_id},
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

    def _format_case_for_prompt(self, case_data: CaseData) -> str:
        """Format case data for the analysis prompt
        
        Args:
            case_data: CaseData object
            
        Returns:
            Formatted prompt string
        """
        # Calculate transaction statistics
        total_amount = sum(t.amount for t in case_data.transactions)
        avg_amount = total_amount / len(case_data.transactions) if case_data.transactions else 0
        
        # Format customer info
        prompt = f"""**Case ID**: {case_data.case_id}

**Customer Profile**:
- Name: {case_data.customer.name}
- Risk Rating: {case_data.customer.risk_rating}
- Date of Birth: {case_data.customer.date_of_birth}
- Occupation: {case_data.customer.occupation or 'Not specified'}
- Customer Since: {case_data.customer.customer_since}
- Address: {case_data.customer.address}

**Account Information**:
"""
        for acc in case_data.accounts:
            prompt += f"- Account {acc.account_id}: {acc.account_type}, Balance: ${acc.current_balance:,.2f}, Opened: {acc.opening_date}\n"
        
        prompt += f"\n**Transaction Summary**:\n"
        prompt += f"- Total Transactions: {len(case_data.transactions)}\n"
        prompt += f"- Total Amount: ${total_amount:,.2f}\n"
        prompt += f"- Average Amount: ${avg_amount:,.2f}\n"
        
        prompt += f"\n**Transaction Details**:\n"
        for t in case_data.transactions[:10]:  # Limit to first 10 transactions
            prompt += f"- {t.transaction_date}: {t.transaction_type} ${t.amount:,.2f} via {t.method}"
            if t.counterparty:
                prompt += f" (Counterparty: {t.counterparty})"
            prompt += "\n"
        
        if len(case_data.transactions) > 10:
            prompt += f"... and {len(case_data.transactions) - 10} more transactions\n"
        
        return prompt

    def _format_accounts(self, accounts: List) -> str:
        """Format accounts for display"""
        result = ""
        for acc in accounts:
            result += f"- Account {acc.account_id}: {acc.account_type}, Balance: ${acc.current_balance:,.2f}\n"
        return result

    def _format_transactions(self, transactions: List) -> str:
        """Format transactions for display"""
        result = ""
        for idx, t in enumerate(transactions[:10], 1):
            line = f"{idx}. {t.transaction_date}: {t.transaction_type} ${t.amount:,.2f} - {t.description}"
            if hasattr(t, 'location') and t.location:
                line += f" ({t.location})"
            result += line + "\n"
        if len(transactions) > 10:
            result += f"... and {len(transactions) - 10} more transactions\n"
        return result

# ===== PROMPT ENGINEERING HELPERS =====

def create_chain_of_thought_framework():
    """Helper function showing Chain-of-Thought structure
    
    TODO: Study this example and adapt for financial crime analysis:
    
    **Analysis Framework** (Think step-by-step):
    1. **Data Review**: What does the data tell us?
    2. **Pattern Recognition**: What patterns are suspicious?
    3. **Regulatory Mapping**: Which regulations apply?
    4. **Risk Quantification**: How severe is the risk?
    5. **Classification Decision**: What category fits best?
    """
    return {
        "step_1": "Data Review - Examine all available information",
        "step_2": "Pattern Recognition - Identify suspicious indicators", 
        "step_3": "Regulatory Mapping - Connect to known typologies",
        "step_4": "Risk Quantification - Assess severity level",
        "step_5": "Classification Decision - Determine final category"
    }

def get_classification_categories():
    """Standard SAR classification categories
    
    TODO: Use these categories in your prompts:
    """
    return {
        "Structuring": "Transactions designed to avoid reporting thresholds",
        "Sanctions": "Potential sanctions violations or prohibited parties",
        "Fraud": "Fraudulent transactions or identity-related crimes",
        "Money_Laundering": "Complex schemes to obscure illicit fund sources", 
        "Other": "Suspicious patterns not fitting standard categories"
    }

# ===== TESTING UTILITIES =====

def test_agent_with_sample_case():
    """Test the agent with a sample case
    
    TODO: Use this function to test your implementation:
    - Create sample case data
    - Initialize agent
    - Run analysis
    - Validate results
    """
    print("🧪 Testing Risk Analyst Agent")
    print("TODO: Implement test case")

if __name__ == "__main__":
    print("🔍 Risk Analyst Agent Module")
    print("Chain-of-Thought reasoning for suspicious activity classification")
    print("\n📋 TODO Items:")
    print("• Design Chain-of-Thought system prompt")
    print("• Implement analyze_case method")
    print("• Add JSON parsing and validation")
    print("• Create comprehensive error handling")
    print("• Test with sample cases")
    print("\n💡 Key Concepts:")
    print("• Chain-of-Thought: Step-by-step reasoning")
    print("• Structured Output: Validated JSON responses")
    print("• Financial Crime Detection: Pattern recognition")
    print("• Audit Logging: Complete decision trails")
