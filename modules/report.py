import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd
import io

def generate_pdf_report(
    classified, ndvi, ndbi, 
    stats, areas, 
    comparison_df, 
    insights, 
    class_cmap
):
    """
    Generate a PDF report using Matplotlib's PDF backend.
    """
    buffer = io.BytesIO()
    
    with PdfPages(buffer) as pdf:
        # Page 1: Overview and Classification
        fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27)) # A4 Landscape
        plt.subplots_adjust(top=0.9, bottom=0.1, hspace=0.3, wspace=0.2)
        fig.suptitle("Satellite Image Analysis Report", fontsize=16, fontweight='bold')
        
        # Classified Map
        axes[0, 0].imshow(classified, cmap=class_cmap)
        axes[0, 0].set_title("Classified Map")
        axes[0, 0].axis('off')
        
        # NDVI Map
        axes[0, 1].imshow(ndvi, cmap='RdYlGn')
        axes[0, 1].set_title("NDVI Index")
        axes[0, 1].axis('off')
        
        # Classification Stats Pie Chart
        labels = ['Vegetation', 'Water', 'Urban', 'Other']
        values = [stats['Vegetation %'], stats['Water %'], stats['Urban %'], stats['Other %']]
        axes[1, 0].pie(values, labels=labels, autopct='%1.1f%%', colors=['#2ca02c', '#1f77b4', '#d62728', '#440154'])
        axes[1, 0].set_title("Class Distribution (%)")
        
        # Area Stats Bar Chart
        area_labels = ['Veg', 'Water', 'Urban']
        area_values = [areas['Vegetation km2'], areas['Water km2'], areas['Urban km2']]
        axes[1, 1].bar(area_labels, area_values, color=['#2ca02c', '#1f77b4', '#d62728'])
        axes[1, 1].set_title("Calculated Area (km²)")
        axes[1, 1].set_ylabel("km²")
        
        pdf.savefig(fig)
        plt.close(fig)
        
        # Page 2: Comparison and Insights
        fig2, (ax_table, ax_text) = plt.subplots(
            2, 1, figsize=(11.69, 8.27), gridspec_kw={'height_ratios': [1, 2]}
        )
        fig2.suptitle("Technical Specs & Insights", fontsize=16, fontweight='bold')

        # Method Comparison Table
        ax_table.axis('tight')
        ax_table.axis('off')
        if comparison_df is not None and not comparison_df.empty:
            table = ax_table.table(
                cellText=comparison_df.values,
                colLabels=comparison_df.columns,
                loc='center',
                cellLoc='center'
            )
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1, 1.5)
            ax_table.set_title("Method Comparison", pad=20)
        else:
            ax_table.text(
                0.5, 0.5,
                "Method Comparison was not enabled.\n"
                "Toggle 'Enable Method Comparison' in the sidebar and re-generate the report.",
                ha='center', va='center',
                transform=ax_table.transAxes,
                fontsize=11, style='italic', color='#555555'
            )
            ax_table.set_title("Method Comparison (Not Available)", pad=20)

        
        # Insights Text
        ax_text.axis('off')
        insights_text = "KEY INSIGHTS:\n\n" + "\n".join([f"• {i}" for i in insights])
        insights_text += f"\n\nENVIRONMENTAL SCORE: {stats['Environmental Score']:.2f}"
        
        ax_text.text(0.05, 0.9, insights_text, transform=ax_text.transAxes, fontsize=12, verticalalignment='top', wrap=True)
        
        pdf.savefig(fig2)
        plt.close(fig2)
        
    buffer.seek(0)
    return buffer
