
from io import BytesIO
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)


def create_prediction_report(
    username,
    transaction_date,
    house_age,
    distance,
    stores,
    latitude,
    longitude,
    predicted_price
):
    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#17365D"),
        fontSize=22,
        spaceAfter=8
    )

    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#52657A"),
        fontSize=10,
        spaceAfter=20
    )

    section_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#17365D"),
        spaceBefore=14,
        spaceAfter=8
    )

    story = []

    story.append(
        Paragraph("EstateIQ", title_style)
    )

    story.append(
        Paragraph(
            "Taiwan Real Estate Price Prediction Report",
            subtitle_style
        )
    )

    story.append(
        Paragraph("Report Details", section_style)
    )

    report_data = [
        ["Generated For", str(username)],
        [
            "Generated On",
            datetime.now().strftime("%d-%m-%Y %I:%M %p")
        ],
        ["Model", "Multiple Linear Regression"]
    ]

    details_table = Table(
        report_data,
        colWidths=[2.0 * inch, 4.5 * inch]
    )

    details_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (0, -1),
             colors.HexColor("#E8EEF7")),
            ("TEXTCOLOR", (0, 0), (-1, -1),
             colors.HexColor("#26364A")),
            ("GRID", (0, 0), (-1, -1), 0.5,
             colors.HexColor("#D1D9E6")),
            ("PADDING", (0, 0), (-1, -1), 9),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
        ])
    )

    story.append(details_table)

    story.append(
        Paragraph("Property Information", section_style)
    )

    property_data = [
        ["Property Feature", "Entered Value"],
        ["Transaction Date", f"{transaction_date:.2f}"],
        ["House Age", f"{house_age:.2f} years"],
        ["Distance to MRT Station", f"{distance:.2f} meters"],
        ["Convenience Stores", str(stores)],
        ["Latitude", f"{latitude:.6f}"],
        ["Longitude", f"{longitude:.6f}"]
    ]

    property_table = Table(
        property_data,
        colWidths=[3.2 * inch, 3.3 * inch]
    )

    property_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5,
             colors.HexColor("#D1D9E6")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#F3F6FA")]),
            ("PADDING", (0, 0), (-1, -1), 9),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
        ])
    )

    story.append(property_table)

    story.append(
        Paragraph("Prediction Result", section_style)
    )

    price_data = [
        ["Estimated Price per Unit Area"],
        [f"{predicted_price:.2f}"]
    ]

    price_table = Table(
        price_data,
        colWidths=[6.5 * inch]
    )

    price_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1),
             colors.HexColor("#E8F1FF")),
            ("TEXTCOLOR", (0, 0), (-1, -1),
             colors.HexColor("#17365D")),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 1), (-1, 1), 20),
            ("PADDING", (0, 0), (-1, -1), 12)
        ])
    )

    story.append(price_table)

    story.append(Spacer(1, 14))

    story.append(
        Paragraph(
            "<b>Price Unit:</b> The dataset expresses price in "
            "10,000 New Taiwan Dollars per Ping "
            "(approximately 3.306 square meters). "
            "This is not the total property price.",
            styles["BodyText"]
        )
    )

    story.append(Spacer(1, 10))

    story.append(
        Paragraph(
            "<b>Disclaimer:</b> This result is a machine-learning "
            "estimate based on historical Taiwan real estate data "
            "from 2012–2013. It is not a current market quotation, "
            "professional valuation, or guarantee of actual selling price.",
            styles["BodyText"]
        )
    )

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "Generated by EstateIQ | Python, Streamlit and "
            "Scikit-learn",
            subtitle_style
        )
    )

    document.build(story)

    pdf_bytes = buffer.getvalue()
    buffer.close()

    return pdf_bytes
