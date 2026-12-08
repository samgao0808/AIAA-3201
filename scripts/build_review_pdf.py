"""Render the Chinese review manuscript, tables and figure references."""
from pathlib import Path
import re
import html
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether

ROOT = Path(__file__).resolve().parents[1]
FONT_DIR = Path('C:/Windows/Fonts')
pdfmetrics.registerFont(TTFont('CJK', str(FONT_DIR / 'msyh.ttc'), subfontIndex=0))
pdfmetrics.registerFont(TTFont('CJKBold', str(FONT_DIR / 'msyhbd.ttc'), subfontIndex=0))
pdfmetrics.registerFontFamily('CJK', normal='CJK', bold='CJKBold')
INK = colors.HexColor('#203046')
ACCENT = colors.HexColor('#137c88')
STYLES = {
    'body': ParagraphStyle('body', fontName='CJK', fontSize=10, leading=17, textColor=INK, spaceAfter=9, wordWrap='CJK'),
    'title': ParagraphStyle('title', fontName='CJKBold', fontSize=22, leading=32, textColor=INK, spaceAfter=18, wordWrap='CJK'),
    'h2': ParagraphStyle('h2', fontName='CJKBold', fontSize=15, leading=23, textColor=ACCENT, spaceBefore=15, spaceAfter=10, keepWithNext=True, wordWrap='CJK'),
    'h3': ParagraphStyle('h3', fontName='CJKBold', fontSize=11, leading=18, textColor=INK, spaceBefore=10, spaceAfter=7, keepWithNext=True, wordWrap='CJK'),
    'cell': ParagraphStyle('cell', fontName='CJK', fontSize=8, leading=12, wordWrap='CJK', textColor=INK),
    'caption': ParagraphStyle('caption', fontName='CJK', fontSize=8.5, leading=14, textColor=colors.HexColor('#526276'), spaceAfter=13, wordWrap='CJK'),
}

def inline(text):
    text = html.escape(text)
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'\[([^\]]+)\]\((https?://[^)]+)\)', r'<link href="\2" color="#126a83">\1</link>', text)
    return text

def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor('#dce5ea'))
    canvas.line(43, 38, A4[0]-43, 38)
    canvas.setFont('CJK', 8)
    canvas.setFillColor(colors.HexColor('#617185'))
    canvas.drawString(43, 25, 'AIAA3201 · 题目4 · 实验与展示主线报告')
    canvas.drawRightString(A4[0]-43, 25, str(doc.page))
    canvas.restoreState()

def build(source=ROOT/'docs/阶段报告.md', output=ROOT/'output/pdf/题四实验与展示主线报告.pdf', title='从照片到三维场景：初始化方法与稀疏观测的影响'):
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = source.read_text(encoding='utf-8').splitlines()
    story=[]
    width=A4[0]-86
    i=0
    while i < len(lines):
        line=lines[i].strip()
        i+=1
        if not line:
            continue
        if line=='<!-- pagebreak -->':
            story.append(PageBreak()); continue
        match=re.fullmatch(r'!\[(.*?)\]\((.*?)\)',line)
        if match:
            caption, path=match.groups()
            image=Image(str((source.parent/path).resolve()))
            scale=min(width/image.imageWidth, 540/image.imageHeight)
            image.drawWidth=image.imageWidth*scale
            image.drawHeight=image.imageHeight*scale
            block=[image,Spacer(1,5),Paragraph(inline(caption),STYLES['caption'])]
            if story and isinstance(story[-1], Paragraph) and story[-1].style.name in ('h2','h3'):
                block.insert(0, story.pop())
            story.append(KeepTogether(block))
            continue
        if line.startswith('|'):
            rows=[line]
            while i<len(lines) and lines[i].strip().startswith('|'):
                rows.append(lines[i].strip()); i+=1
            cells=[]
            for row in rows:
                parts=[c.strip() for c in row.strip('|').split('|')]
                if all(re.fullmatch(r':?-+:?',c) for c in parts):
                    continue
                cells.append([Paragraph(inline(c),STYLES['cell']) for c in parts])
            table=Table(cells,colWidths=[width/len(cells[0])]*len(cells[0]),repeatRows=1,hAlign='LEFT')
            table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e0eff0')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f4f7f9')]),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),('LINEBELOW',(0,0),(-1,0),.5,ACCENT)]))
            block=[table]
            if story and isinstance(story[-1], Paragraph) and story[-1].style.name in ('h2','h3'):
                block.insert(0, story.pop())
            story.extend([KeepTogether(block),Spacer(1,12)]); continue
        style='body'
        if line.startswith('# '): style='title'; line=line[2:]
        elif line.startswith('## '): style='h2'; line=line[3:]
        elif line.startswith('### '): style='h3'; line=line[4:]
        elif line.startswith('- '): line='• '+line[2:]
        story.append(Paragraph(inline(line),STYLES[style]))
    doc=SimpleDocTemplate(str(output),pagesize=A4,rightMargin=43,leftMargin=43,topMargin=43,bottomMargin=53,title=title,author='Xingjian LI / Xiangnan GAO')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    print(output)

if __name__=='__main__':
    build()
