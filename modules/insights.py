def generate_insights(stats, areas):
    """
    Generate rule-based insights based on stats and areas.
    """
    veg_pct = stats["Vegetation %"]
    water_pct = stats["Water %"]
    urban_pct = stats["Urban %"]
    env_score = stats["Environmental Score"]
    
    insights = []
    
    # Urban dominant
    if urban_pct > veg_pct and urban_pct > water_pct:
        insights.append("🏙️ Urban area dominates this region. Suggests high built-up density.")
    elif urban_pct > 30:
        insights.append("🏢 Significant urban footprint detected (>30%).")
        
    # Vegetation
    if veg_pct > 50:
        insights.append("🌳 Region shows healthy vegetation cover (>50%).")
    elif veg_pct < 10:
        insights.append("⚠️ Critically low vegetation cover detected.")
        
    # Water
    if water_pct > 20:
        insights.append("💧 Substantial water bodies present in the area.")
        
    # Environmental Score
    if env_score > 20:
        insights.append("✅ Environmental Score is High. Positive balance of nature vs development.")
    elif env_score < 0:
        insights.append("🚨 Environmental Score is Low (Negative). Urbanization exceeds natural cover.")
    else:
        insights.append("⚖️ Balanced environmental profile.")
        
    return insights

def generate_change_insights(p_stats, r_stats):
    """
    Compare two sets of stats and generate change insights.
    """
    veg_diff = r_stats["Vegetation %"] - p_stats["Vegetation %"]
    urban_diff = r_stats["Urban %"] - p_stats["Urban %"]
    
    insights = []
    
    if veg_diff < -5:
        insights.append(f"📉 Significant vegetation loss detected ({abs(veg_diff):.2f}%).")
    elif veg_diff > 5:
        insights.append(f"📈 Notable greening/reforestation observed ({veg_diff:.2f}%).")
        
    if urban_diff > 5:
        insights.append(f"🏗️ Rapid urban expansion identified ({urban_diff:.2f}%).")
        
    return insights
