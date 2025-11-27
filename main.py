from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import asyncio
import json
from Agents.ResearchAgent import ResearchAgent
from Agents.StockMarketAgent import StockAgent
from Agents.SynthesisAgent import run_synthesis_agent
from Agents.KGAgent import run_knowledge_graph_agent
from typing import Callable, Any, List, Tuple

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

async def run_functions_in_parallel(functions_with_args: List[Tuple[Callable, Any]]):
    """
    Run multiple functions in parallel and return their results.

    Args:
        functions_with_args: A list of tuples (func, *args)
            - func: function to call
            - *args: positional arguments to pass to func

    Returns:
        List of results in the same order as the input functions
    """
    tasks = [
        asyncio.to_thread(func, *args)
        for func, *args in functions_with_args
    ]
    return await asyncio.gather(*tasks)

async def start_workflow(user_query: str):
    # ----------------------------------------------------------------------------------------------------------------------------------------
    # -----------------------------------------------START------------------------------------------------------------------------------------
    # ----------------------------------------------------------------------------------------------------------------------------------------
    update = {
      "type": "update",
      "message": f"Processing your query....",
      "progress": 20
    }

    yield f"data: {json.dumps(update)}\n\n"
    # ----------------------------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------1. Research Agent Call------------------------------------------------------------------------
    # ----------------------------------------------------------------------------------------------------------------------------------------
    research_produced = """
      Nvidia: At the Heart of the AI Revolution—Is Now the Time to Invest?
      Executive Summary
      Nvidia remains the dominant force powering the global artificial intelligence (AI) boom, consistently surpassing earnings expectations and driving the data-center buildout underpinning the next generation of technology. Despite recent volatility in tech stocks and mounting debates over the sustainability of AI-driven growth, multiple expert sources agree: Nvidia’s fundamentals are strong, AI demand is accelerating, and the company retains a significant competitive edge. However, investors must weigh risks including elevated valuations, rising competition, regulatory uncertainty, and pockets of market exuberance reminiscent of past tech bubbles.

      Background & Context
      Nvidia’s transformation from a leading graphics processing unit (GPU) maker to the de facto engine of the AI era has reshaped the tech investment landscape. Since the launch of generative AI tools like ChatGPT, Nvidia’s chips have become essential for cloud hyperscalers, sovereign AI projects, and enterprises aiming to harness advanced machine learning. This demand catapulted Nvidia to a $5 trillion market cap in 2025, briefly making it the world’s most valuable publicly traded company (Schwab, UBS, Bloomberg).

      The broader AI market is witnessing unprecedented capital expenditures from tech giants—Meta, Amazon, Microsoft, and Alphabet—with combined AI capex projected to reach $267-280 billion in 2025 (UBS). Yet, concerns echo from the dot-com era: are we witnessing sustainable growth or speculative excess?

      Key Findings
      Earnings & Guidance
      Nvidia’s recent earnings "blew past Wall Street expectations," with CEO Jensen Huang reporting “off the charts” sales of Blackwell AI chips and a $500 billion order book for 2025-26 (NBC News, Investopedia).
      Q3 2025 revenue grew 55.6% YoY to $46.7 billion; Q4 guidance points to $65 billion in sales, exceeding analyst forecasts by $3 billion (Bloomberg, Schwab).
      Gross margins, while slightly down from their peak, remain robust at ~73%, with analysts watching for signs of pricing pressure as competition intensifies (Schwab).
      AI Market Demand
      AI remains the “most important macro factor” for global growth through at least 2026, according to Barclays and other leading analysts (Investopedia).
      Capex by cloud hyperscalers and sovereign nations is fueling Nvidia’s growth, with sovereign AI projects and large-scale partnerships (e.g., Saudi Arabia, Germany, UK) emerging as major revenue drivers (Seeking Alpha, IBD).
      The company is expanding into new growth areas such as robotics, autonomous vehicles, and AI software platforms.
      Valuation & Competition
      Nvidia trades at elevated valuations (forward P/E ~30 vs. S&P 500’s ~22), requiring continued outsized performance to justify share prices (Schwab).
      Rivals like AMD, Intel, and custom chips from hyperscalers (e.g., Google’s Ironwood) are ramping up, but Nvidia retains an estimated 80-90% share of the AI chip market (Schwab, UBS).
      Some hyperscalers and AI players are diversifying their supply chains, and analysts are watching for any signs of saturation in AI chip demand.
      Market Risks & Skepticism
      Concerns about an AI bubble are growing, with some experts warning of “circular” dealmaking and overinvestment reminiscent of the dot-com era (Yale Insights, NBC News).
      Recent studies, such as MIT’s, suggest a majority of corporate generative AI pilots have yet to deliver meaningful ROI, highlighting the risk of near-term overexuberance (Yale Insights).
      Macro risks include U.S.-China chip export restrictions, evolving tariff policies, and the potential for short-term volatility if big tech capex slows (UBS, Schwab).
      Impact Analysis
      Stakeholder Perspectives
      Investors: Nvidia is seen as a “sentiment anchor” for the tech sector. Strong earnings buoy the broader market, while any miss could trigger outsized reactions (Investopedia, Bloomberg).
      Tech Giants: Continued heavy AI investment by Microsoft, Meta, Amazon, and Alphabet underpins Nvidia’s growth, but these players are also exploring alternative chip suppliers and in-house designs (Schwab, IBD).
      Regulators: Trade and export policies remain a risk, but the AI chip supply chain’s global diversification reduces exposure to China-specific shocks (UBS).
      Industry: The AI investment boom is driving innovation across sectors (retail, CPG, automotive, healthcare), but only select leaders are reaping disproportionate gains (Nvidia 2024 Retail Report).
      Societal Effects
      AI’s rapid adoption is reshaping labor markets, business models, and geopolitical dynamics. While some predict mass displacement, others see productivity gains and transformation across industries.
      Future Outlook
      Emerging Trends
      AI Capex Supercycle: The investment boom is expected to continue, with AI infrastructure, cloud, and sovereign AI projects leading the charge (UBS, Seeking Alpha).
      Competition: AMD, Intel, and custom hyperscaler chips are advancing, potentially eroding Nvidia’s share over time, though the “AI pie” is still growing (Schwab).
      Regulation: Tariffs and export controls could amplify volatility but are unlikely to derail the AI growth story unless global supply chains are significantly disrupted (UBS).
      Predictions & Scenarios
      Most experts expect Nvidia’s earnings to grow at 25%+ in 2025, outpacing the broader tech sector (UBS).
      The AI-driven revenue supercycle is projected to last through at least 2027, but growth rates between the “Magnificent Seven” and the broader S&P 500 may begin to converge (Yale Insights).
      A market correction is possible if AI enthusiasm materially outpaces real-world adoption, but current fundamentals support continued leadership by Nvidia.
      Expert Insights
      “AI spending isn’t just holding up, it’s accelerating. That’s exactly what the market needed to see.”
      — Jake Behan, Head of Capital Markets, Direxion (Investopedia)

      “We expect AI to be the most important macro factor in 2026… fears of a collapse in the AI narrative are overdone.”
      — Ajay Rajadhyaksha, Barclays (Investopedia)

      “Nvidia is ground zero for the entire Artificial Intelligence build out.”
      — Chris Zaccarelli, CIO, Northlight Asset Management (Investopedia)

      “While the commercial outlook for AI among business leaders was enthusiastic, there were significant pockets of concern… 40% raised significant concerns about the direction of AI exuberance, believing a correction to be imminent.”
      — Jeffrey Sonnenfeld, Yale (Yale Insights)

      “AI revolution is a true revolution… [but] I am cautious about valuations and what people think can be accomplished in the short term.”
      — Alan Patricof, Greycroft (Yale Insights)

      Sources & Methodology
      Primary Sources
      Investopedia, “What Do Nvidia's Earnings Mean for the AI Trade and Markets? Experts Weigh In” (Nov 20, 2025)
      Schwab, “Nvidia Earnings Ahead: AI Demand, Margins In-Focus” (Nov 17, 2025)
      UBS, “Daily: NVIDIA results support positive AI growth outlook” (Mar 8, 2025)
      Yale Insights, “This Is How the AI Bubble Bursts” (Oct 8, 2025)
      NBC News, “Nvidia’s strong earnings signal there’s still room in the AI boom” (Nov 20, 2025)
      Seeking Alpha, “Nvidia: The Next Growth Frontier Is Sovereign AI” (Nov 25, 2025)
      Bloomberg, “Nvidia Eases AI Jitters as Capital Keeps Coming” (Nov 21, 2025)
      Investor’s Business Daily, “Nvidia Stock Rises Amid Open AI’s ChatGPT News” (Aug 8, 2025)
      Nvidia, “State of AI in Retail & CPG Annual Report 2024” (Apr 25, 2024)
      Research Methodology
      Prioritized recent (2024-2025), authoritative sources with direct earnings analysis, expert commentary, and market data.
      Cross-referenced financial metrics and forecasts from multiple outlets (Schwab, UBS, Bloomberg, IBD).
      Incorporated diverse viewpoints from industry insiders, analysts, and academic experts.
      Verified all statistics and quotes directly from cited sources.
      Synthesized findings to balance bullish and skeptical perspectives, contextualizing within broader market and macroeconomic trends.
      Conclusion: Nvidia remains a compelling investment in the current AI market, supported by robust fundamentals, sustained demand, and long-term growth catalysts. The company is not without risks—valuation, competition, and macro shocks could impact performance—but its central role in the AI ecosystem justifies continued attention. Prudent investors should monitor macro trends, competitive dynamics, and signs of speculative excess, but on current evidence, Nvidia retains its leadership in the AI-driven economic transformation.
    """

    update = {
        "type": "update",
        "message": f"Searched the web for public info on your query...",
        "progress": 40,
        "artifact_data": research_produced,
        "artifact_type": "text",
        "artifact_name": "Research Agent Output"
    }
    
    yield f"data: {json.dumps(update)}\n\n"
    # ----------------------------------------------------------------------------------------------------------------------------------------
    # ---------------------------------------2. Stock Analysis Agent Call---------------------------------------------------------------------
    # ----------------------------------------------------------------------------------------------------------------------------------------
    stock_analysis_produced = """
      Executive Summary: NVIDIA (NVDA) stands as the dominant hardware supplier for the AI revolution, with recent results and outlook confirming both its market leadership and the scale of global AI demand. The company’s fiscal 2025 revenue more than doubled to $130.5B (+114% YoY), with net income surging 145% to $72.9B and operating margins expanding. Nearly 88% of revenues now come from its Data Center segment, which powers the infrastructure behind generative AI and large language models. While NVDA’s valuation is rich, its growth trajectory and technological barriers to entry remain unmatched.

      Structured Analysis:

      Fundamentals:

      Revenue (FY25): $130.5B (up 114% YoY)
      Net Income (FY25): $72.9B (up 145% YoY)
      Gross Margin: 75%+ (industry-leading)
      EPS (FY25): $2.94 (up 147% YoY, split-adjusted)
      Data Center Revenue (FY25): $115.2B (+142% YoY)
      Cash Flow: Strong, with $16.6B in Q4 op. cash flow; $65.9B in shareholders’ equity
      Balance Sheet: Ample liquidity, low net leverage, aggressive share buybacks
      Market Sentiment:

      NVDA is widely viewed as the “bellwether” for the global AI buildout, often moving the entire tech sector.
      Despite high expectations, the company consistently beats consensus and guides higher.
      The stock has been volatile but resilient, up ~65% YoY, with brief pullbacks on macro or competitive news (e.g., DeepSeek’s efficient AI model).
      Analysts and tech giants see no slowdown in AI infrastructure spend; “no customer wants to lose their place in line” for NVIDIA’s next-gen chips.
      Industry Context & Competitive Position:

      NVIDIA’s Blackwell and Hopper GPUs are the clear standard for cloud AI and LLM training/inference.
      All major cloud providers (AWS, GCP, Azure, Oracle) are scaling NVIDIA-based infrastructure.
      The company is now a full-stack AI platform (hardware, networking, software, microservices).
      Competition (AMD, Intel, custom ASICs, new AI models) is intensifying but NVIDIA’s software and ecosystem lead (CUDA, NIM microservices) form high switching costs.
      Global “AI factories” and sovereign AI infrastructure are driving demand beyond Big Tech.
      Growth Prospects & Catalysts:

      Next-gen Blackwell chips are ramping faster than any prior platform, with “billions in sales” in the first quarter.
      Guidance for FY26 Q1 revenue: $43B (+65% YoY) — still accelerating.
      Expansion into agentic AI, automotive/robotics, industrial digital twins, and custom AI services.
      Share buybacks, industry partnerships, and new verticals (robotics, Omniverse, automotive) support long-term growth.
      Risks:

      Valuation risk: NVDA trades at a premium; any slowdown or AI “capex digestion” could trigger sharp corrections.
      Competition: Custom silicon (TPUs, ASICs), open-source AI models, and efficiency innovations could narrow NVIDIA’s moat over time.
      Geopolitical: Export controls (esp. to China), supply chain disruptions, or trade disputes could impact growth.
      Customer concentration: Heavy reliance on cloud hyperscalers, though customer base is diversifying.
      Forward Outlook:

      The AI infrastructure build-out appears structural and global, not cyclical.
      Near-term volatility may arise from macro shocks or competitive headlines, but demand signals remain robust.
      NVIDIA’s scale, innovation pace, and ecosystem advantages position it as the primary beneficiary of the AI hardware cycle for the next several years.
      Conclusion: NVIDIA’s financial and operational performance, coupled with the secular AI trend, makes it a compelling investment for those seeking exposure to AI infrastructure. The main risks relate to valuation, competition, and macro/geopolitical factors, but the company’s scale and innovation lead provide strong downside protection. For long-term investors with risk tolerance for volatility, NVDA remains a top-tier way to play the ongoing AI transformation.

      Recommendation: Favorable for investment, provided you are comfortable with volatility and high-growth stock valuations. Maintain a long-term horizon and monitor for shifts in competitive dynamics or AI demand signals.

      (For detailed financials, refer to NVDA’s FY2025 Annual Report and Q3/Q4 press releases.)
    """

    update = {
        "type": "update",
        "message": f"Conducted Stock Market Analysis...",
        "progress": 60,
        "artifact_data": stock_analysis_produced,
        "artifact_type": "text",
        "artifact_name": "Stock Analysis Agent Output"
    }
    
    yield f"data: {json.dumps(update)}\n\n"
    # ----------------------------------------------------------------------------------------------------------------------------------------
    # ---------------------------------------2. Accumulation of Data--------------------------------------------------------------------------
    # ----------------------------------------------------------------------------------------------------------------------------------------
    functions_to_run = [
      (run_synthesis_agent, user_query, research_produced, stock_analysis_produced),
      (run_knowledge_graph_agent, user_query, research_produced, stock_analysis_produced),
    ]

    results = await run_functions_in_parallel(functions_to_run)  # Fixed: removed asyncio.run()

    synthesis_output, kg_output = results

    update = {
      "type": "update",
      "message": "Accumulation of information completed",
      "progress": 60,
    }

    yield f"data: {json.dumps(update)}\n\n"
    # ----------------------------------------------------------------------------------------------------------------------------------------
    # ----------------------------------------------------------------------------------------------------------------------------------------
    final = {
      "type": "final",
      "message": f"Processing complete!",
      "result": {
        "status": "success",
        "task": user_query,
        "data": {
          "web_based_research": research_produced,
          "stock_analysis_research": stock_analysis_produced,
          "synthesis": synthesis_output,
          "knowledge_graph": kg_output,
        }
      }
    }
    # ----------------------------------------------------------------------------------------------------------------------------------------
    # ----------------------------------------------------------------------------------------------------------------------------------------
    yield f"data: {json.dumps(final)}\n\n"

@app.get("/stream")
async def stream(user_prompt: str = "User's prompt"):
    return StreamingResponse(
        start_workflow(user_prompt),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )

@app.get("/")
async def root():
    return {"message": "FastAPI streaming server is running"}