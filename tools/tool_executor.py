"""
Tool Executor - Manages and executes various tools for the AI agent
Tools include: mortgage calculator, property search, market analysis, etc.
"""
import logging
from typing import Dict, Any, Callable, Optional
from abc import ABC, abstractmethod
import httpx

from config import settings

logger = logging.getLogger(__name__)


class BaseTool(ABC):
    """Base class for all tools."""
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Tool name."""
        pass
    
    @property
    @abstractmethod
    def description(self) -> str:
        """Tool description."""
        pass
    
    @abstractmethod
    async def execute(self, **kwargs) -> Dict[str, Any]:
        """Execute the tool with given parameters."""
        pass


class MortgageCalculatorTool(BaseTool):
    """Calculate mortgage payments and affordability."""
    
    @property
    def name(self) -> str:
        return "mortgage_calculator"
    
    @property
    def description(self) -> str:
        return "Calculate monthly mortgage payments, total interest, and affordability"
    
    async def execute(self, **kwargs) -> Dict[str, Any]:
        """
        Calculate mortgage details.
        
        Parameters:
            property_price: float - Property price
            down_payment: float - Down payment amount
            loan_term_years: int - Loan term in years (default 30)
            interest_rate: float - Annual interest rate (optional, will estimate if not provided)
            credit_score: int - Credit score (used to estimate rate)
        """
        try:
            property_price = float(kwargs.get("property_price", 0))
            down_payment = float(kwargs.get("down_payment", 0))
            loan_term_years = int(kwargs.get("loan_term_years", 30))
            credit_score = kwargs.get("credit_score", 700)
            
            # Calculate loan amount
            loan_amount = property_price - down_payment
            
            # Estimate interest rate based on credit score if not provided
            interest_rate = kwargs.get("interest_rate")
            if not interest_rate:
                interest_rate = self._estimate_interest_rate(credit_score)
            
            # Calculate monthly payment
            monthly_rate = interest_rate / 100 / 12
            num_payments = loan_term_years * 12
            
            if monthly_rate > 0:
                monthly_payment = loan_amount * (
                    monthly_rate * (1 + monthly_rate) ** num_payments
                ) / ((1 + monthly_rate) ** num_payments - 1)
            else:
                monthly_payment = loan_amount / num_payments
            
            total_payment = monthly_payment * num_payments
            total_interest = total_payment - loan_amount
            
            # Calculate PMI if down payment < 20%
            down_payment_percent = (down_payment / property_price) * 100
            pmi_monthly = 0
            if down_payment_percent < 20:
                pmi_monthly = loan_amount * 0.005 / 12  # 0.5% annual PMI
            
            # Estimate property tax and insurance
            property_tax_monthly = property_price * 0.012 / 12  # 1.2% annual
            insurance_monthly = property_price * 0.005 / 12  # 0.5% annual
            
            total_monthly = monthly_payment + pmi_monthly + property_tax_monthly + insurance_monthly
            
            return {
                "loan_amount": round(loan_amount, 2),
                "interest_rate": round(interest_rate, 3),
                "monthly_principal_interest": round(monthly_payment, 2),
                "monthly_pmi": round(pmi_monthly, 2),
                "monthly_property_tax": round(property_tax_monthly, 2),
                "monthly_insurance": round(insurance_monthly, 2),
                "total_monthly_payment": round(total_monthly, 2),
                "total_interest": round(total_interest, 2),
                "total_cost": round(total_payment + down_payment, 2),
                "down_payment_percent": round(down_payment_percent, 2)
            }
            
        except Exception as e:
            logger.error(f"Error in mortgage calculator: {str(e)}")
            raise
    
    def _estimate_interest_rate(self, credit_score: int) -> float:
        """Estimate interest rate based on credit score."""
        if credit_score >= 760:
            return 6.5
        elif credit_score >= 700:
            return 6.8
        elif credit_score >= 660:
            return 7.2
        elif credit_score >= 620:
            return 7.8
        else:
            return 8.5


class PropertySearchTool(BaseTool):
    """Search for properties using external APIs."""
    
    @property
    def name(self) -> str:
        return "property_search"
    
    @property
    def description(self) -> str:
        return "Search for properties by location, price, beds, etc."
    
    async def execute(self, **kwargs) -> Dict[str, Any]:
        """
        Search for properties.
        
        Parameters:
            location: str - City, state, or ZIP code
            max_price: float - Maximum price
            min_beds: int - Minimum bedrooms
            property_type: str - Property type
        """
        try:
            # This would integrate with real estate APIs (Zillow, Realtor.com, etc.)
            # For now, return mock data
            
            location = kwargs.get("location", "")
            max_price = kwargs.get("max_price", 1000000)
            min_beds = kwargs.get("min_beds", 1)
            
            # Mock response - replace with actual API call
            properties = [
                {
                    "address": f"123 Main St, {location}",
                    "price": 450000,
                    "beds": 3,
                    "baths": 2,
                    "sqft": 1800,
                    "property_type": "Single Family",
                    "listing_url": "https://example.com/listing1"
                },
                {
                    "address": f"456 Oak Ave, {location}",
                    "price": 385000,
                    "beds": 2,
                    "baths": 2,
                    "sqft": 1400,
                    "property_type": "Condo",
                    "listing_url": "https://example.com/listing2"
                }
            ]
            
            # Filter by criteria
            filtered = [
                p for p in properties
                if p["price"] <= max_price and p["beds"] >= min_beds
            ]
            
            return {
                "count": len(filtered),
                "properties": filtered,
                "search_criteria": {
                    "location": location,
                    "max_price": max_price,
                    "min_beds": min_beds
                }
            }
            
        except Exception as e:
            logger.error(f"Error in property search: {str(e)}")
            raise


class MarketAnalysisTool(BaseTool):
    """Analyze real estate market trends."""
    
    @property
    def name(self) -> str:
        return "market_analysis"
    
    @property
    def description(self) -> str:
        return "Get market trends, median prices, and market health for an area"
    
    async def execute(self, **kwargs) -> Dict[str, Any]:
        """
        Analyze market for a location.
        
        Parameters:
            location: str - City, state, or ZIP code
        """
        try:
            location = kwargs.get("location", "")
            
            # Mock data - would integrate with real market APIs
            return {
                "location": location,
                "median_price": 425000,
                "price_trend": "+5.2%",
                "days_on_market": 32,
                "inventory_level": "low",
                "market_temperature": "hot",
                "competition_level": "high",
                "forecast": "Prices expected to rise 3-4% over next 6 months"
            }
            
        except Exception as e:
            logger.error(f"Error in market analysis: {str(e)}")
            raise


class AffordabilityCalculatorTool(BaseTool):
    """Calculate how much house a user can afford."""
    
    @property
    def name(self) -> str:
        return "affordability_calculator"
    
    @property
    def description(self) -> str:
        return "Calculate maximum affordable home price based on income and debts"
    
    async def execute(self, **kwargs) -> Dict[str, Any]:
        """
        Calculate affordability.
        
        Parameters:
            annual_income: float - Annual gross income
            monthly_debts: float - Monthly debt payments
            down_payment: float - Available down payment
            credit_score: int - Credit score
        """
        try:
            annual_income = float(kwargs.get("annual_income", 0))
            monthly_debts = float(kwargs.get("monthly_debts", 0))
            down_payment = float(kwargs.get("down_payment", 0))
            credit_score = kwargs.get("credit_score", 700)
            
            monthly_income = annual_income / 12
            
            # 28% front-end ratio (housing costs)
            max_monthly_housing = monthly_income * 0.28
            
            # 36% back-end ratio (all debts including housing)
            max_monthly_total = monthly_income * 0.36
            max_monthly_housing_with_debts = max_monthly_total - monthly_debts
            
            # Use the lower of the two
            max_monthly_payment = min(max_monthly_housing, max_monthly_housing_with_debts)
            
            # Estimate interest rate
            interest_rate = MortgageCalculatorTool()._estimate_interest_rate(credit_score)
            monthly_rate = interest_rate / 100 / 12
            num_payments = 30 * 12
            
            # Calculate max loan amount
            if monthly_rate > 0:
                max_loan = max_monthly_payment * (
                    ((1 + monthly_rate) ** num_payments - 1) /
                    (monthly_rate * (1 + monthly_rate) ** num_payments)
                )
            else:
                max_loan = max_monthly_payment * num_payments
            
            max_price = max_loan + down_payment
            
            return {
                "max_home_price": round(max_price, 2),
                "max_loan_amount": round(max_loan, 2),
                "down_payment": round(down_payment, 2),
                "estimated_monthly_payment": round(max_monthly_payment, 2),
                "estimated_interest_rate": round(interest_rate, 3),
                "debt_to_income_ratio": round((monthly_debts / monthly_income) * 100, 2)
            }
            
        except Exception as e:
            logger.error(f"Error in affordability calculator: {str(e)}")
            raise


class ToolExecutor:
    """Manages and executes all available tools."""
    
    def __init__(self):
        """Initialize all tools."""
        self.tools: Dict[str, BaseTool] = {
            "mortgage_calculator": MortgageCalculatorTool(),
            "property_search": PropertySearchTool(),
            "market_analysis": MarketAnalysisTool(),
            "affordability_calculator": AffordabilityCalculatorTool()
        }
        
        logger.info(f"Tool Executor initialized with {len(self.tools)} tools")
    
    async def execute(self, tool_name: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a tool by name with given parameters."""
        if tool_name not in self.tools:
            raise ValueError(f"Tool '{tool_name}' not found")
        
        tool = self.tools[tool_name]
        logger.info(f"Executing tool: {tool_name}")
        
        result = await tool.execute(**parameters)
        return {"tool": tool_name, "result": result}
    
    def get_tool_descriptions(self) -> Dict[str, str]:
        """Get descriptions of all available tools."""
        return {name: tool.description for name, tool in self.tools.items()}
