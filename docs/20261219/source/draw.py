"""Draw the report with editable SVG primitives, then rasterize PNG via librsvg."""
import argparse
import json
from math import atan2, cos, sin
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "data.json").read_text())
INK, GREY, LINE, BG = "#162F48", "#486075", "#D6E1E8", "#F3F7FA"
BLUE, TEAL, WARM, AMBER = "#2A5AA4", "#00786D", "#B34421", "#97570C"
PALE, MINT, SAND = "#EDF4FF", "#E6F6F2", "#FFF5E6"
COLORS = {"G1": BLUE, "G2": TEAL}
W = 1200


class Fig:
    def __init__(self, height, title, tag):
        self.h = height
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{2*W}" height="{2*height}" viewBox="0 0 {W} {height}">',
                      f"<title>{escape(title)}</title>", '<rect width="100%" height="100%" fill="white"/>',
                      '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">']
        self.box(24, 18, 7, 31, TEAL)
        self.t(46, 45, title, 30, INK, 700)
        self.t(1172, 43, tag, 21, GREY, 500, "end")
        self.line(24, 68, 1176, 68, LINE, 2)

    def t(self, x, y, s, size=22, color=INK, weight=400, align="start"):
        self.parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-weight="{weight}" font-size="{size}" text-anchor="{align}">{escape(str(s))}</text>')

    def mid(self, x, y, s, *args):
        self.t(x, y, s, *args, align="middle")

    def box(self, x, y, w, h, fill, outline="none", r=0, dash=""):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{outline}" stroke-width="2" stroke-dasharray="{dash or "none"}"/>')

    def circle(self, x, y, r, color, edge="none", sw=2):
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}" stroke="{edge}" stroke-width="{sw}"/>')

    def path(self, pts, color=INK, sw=2, dash="", fill="none"):
        coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        self.parts.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round" fill="{fill}" stroke-dasharray="{dash or "none"}"/>')

    def line(self, x, y, u, v, *args):
        self.path([(x,y), (u,v)], *args)

    def arrow(self, pts, color=GREY, sw=2.7, dash=""):
        (x, y), (u, v) = pts[-2:]
        a = atan2(v-y, u-x)
        tip = [(u-13*cos(a+b), v-13*sin(a+b)) for b in (-0.45, 0.45)]
        self.path(pts[:-1]+[(u-5*cos(a), v-5*sin(a))], color, sw, dash)
        self.path([tip[0], (u,v), tip[1], tip[0]], color, 1, "", color)

    def note(self, msg):
        self.box(24, self.h-60, 1152, 50, BG, r=4)
        self.t(40, self.h-27, msg, 21, GREY, 500)

    def save(self, stem):
        from gi import require_version
        require_version("Rsvg", "2.0")
        from gi.repository import Rsvg
        svg = "\n".join(self.parts + ["</g></svg>"]) + "\n"
        if ARGS.svg:
            (HERE / "svg").mkdir(exist_ok=True)
            (HERE / "svg" / (stem + ".svg")).write_text(svg)
        out = HERE.parent / "figures"
        out.mkdir(exist_ok=True)
        image = Rsvg.Handle.new_from_data(svg.encode()).get_pixbuf()
        image.savev(str(out / (stem + ".png")), "png", [], [])


def case():
    a = DATA["R_S2"]
    f = Fig(606, "左转路口的仿真轨迹与首帧选轨", "S2   /   CLS-R   ·   开发场景")
    f.t(30, 111, "前 10 s 的后轴轨迹", 25, INK, 700)
    f.t(665, 111, "G2 首帧的 6 条候选", 25, INK, 700)
    f.line(636, 93, 636, 516, LINE, 2)
    x, y = lambda v: 77 + 5.1*v, lambda v: 436 - 5.1*v
    f.t(32, 158, "向左 / m", 20, GREY)
    for i in range(0, 101, 20):
        f.line(x(i), y(-4), x(i), y(50), LINE, 1.3)
        f.mid(x(i), 486, i, 20, GREY)
    for i in range(0, 51, 10):
        f.line(x(0), y(i), x(102), y(i), LINE, 1.3)
        f.t(61, y(i)+7, i, 20, GREY, 400, "end")
    f.mid(330, 521, "向前 / m", 21, GREY)
    for g, col, dash in [("expert", INK, ""), ("G2", TEAL, ""), ("G1", BLUE, "10 7")]:
        coords = [(x(u), y(v)) for u,v in a["xy_m_approx_0p5s"][g]]
        f.path(coords, col, 5, dash)
        f.circle(*coords[-1], 6, col, "white")
    f.t(421, 214, "专家日志", 22, INK, 700)
    f.t(537, 358, "G1", 23, BLUE, 700)
    f.t(585, 460, "G2", 23, TEAL, 700)
    f.circle(x(0),y(0),6, "white", INK, 3)
    f.t(86, 412, "起点", 20, GREY)
    for xx, s in [(699, "编号"), (880, "模仿置信度"), (1088, "4 s 离线筛查")]:
        f.mid(xx, 159, s, 21, GREY, 500)
    for n,c in enumerate(sorted(a["candidates"], key=lambda z: -z["prob"])):
        yy = 202+49*n
        color = WARM if c["is_selected"] else TEAL if c["valid"] else GREY
        if c["is_selected"]:
            f.box(656, yy-30, 518, 47, "#FFF0E9", r=5)
        f.mid(699, yy+1, c["candidate_id"], 24, color, 700)
        f.box(748, yy-16, 151, 13, "#E5ECF0", r=2)
        f.box(748, yy-16, 151*c["prob"]/.4, 13, color, r=2)
        f.t(993, yy, f'{100*c["prob"]:.2f}%', 21, color, 500, "end")
        s = "通过" if c["valid"] else f'{c["first_conflict_s"]:.1f} s 接触'
        f.mid(1088, yy, s, 21, color, 500)
    f.t(660, 516, "橙色行表示首帧实际选中的候选。", 20, GREY)
    f.note("左图为逐周期重规划后的轨迹。右图将首帧候选与记录的交通参与者对齐，接触时刻只适用于该次离线检查。")
    f.save("01-left-turn")


def flow():
    f = Fig(750, "研究流程与各阶段的判断依据", "进展截至 2026 年 12 月 19 日")
    for x,s in [(110,"研究阶段"), (355,"主要工作"), (794,"判断依据")]:
        f.t(x, 111, s, 22, GREY, 500)
    items = [
        ("数据与接口", "按日志划分训练与开发数据", "验证坐标变换与 LQR 跟踪", "跨集时间窗无重叠", "直行、圆弧与刹停用例"),
        ("配对基线", "同预算训练 G1 / G2", "冻结权重，复核 3 场双闭环", "开环误差与逐场官方分数", "同快照覆盖率与错选率"),
        ("周车推演", "冻结 G2，构建周车监督", "对比匀速外推与条件推演", "1 / 2 / 4 s 事实预测误差", "候选置换与动作敏感性"),
        ("风险选轨", "共用几何检查、重排与回退", "在 3 个开发场景联调 G3 / G4", "拒绝原因、全拒绝回退", "候选覆盖与跟踪偏差"),
        ("主对照与归因", "冻结 12 场清单及评分规则", "运行 5 组双闭环，另做门控消融", "逐场分差、通行代价与失败", "推理时延与显存峰值"),
    ]
    for i,(title,w1,w2,m1,m2) in enumerate(items):
        y = 176+i*110
        if i%2 == 0:
            f.box(94, y-45, 1080, 94, BG, r=5)
        col = TEAL if i<2 else AMBER
        if i<4:
            f.arrow([(55,y+24),(55,y+84)], GREY, 2.4, "6 6" if i else "")
        f.circle(55, y, 22, col if i<2 else "white", col, 2)
        f.mid(55, y+8, i+1, 23, "white" if i<2 else col, 700)
        f.t(110, y-4, title, 24, INK, 700)
        f.t(110, y+30, "已完成" if i<2 else "计划开展", 20, col, 500)
        for x,l1,l2 in [(355,w1,w2),(794,m1,m2)]:
            f.t(x, y-5, l1, 22)
            f.t(x, y+29, l2, 22)
    f.note("开发场景用于定位问题。主对照将分列 3 个开发场景与其余 9 场，保留失败、缺测和有效零分。")
    f.save("02-workflow")


def architecture():
    """Print adaptation of the four stages and baseline bypass of docs/code_artifact.html."""
    f = Fig(828, "闭环轨迹规划系统架构", "蓝、绿为已接通部分   /   橙、紫为拟议模块")
    cols = [("#1D4ED8", "#EFF6FF", "01  三流场景编码", "G1 / G2 已冻结"),
            ("#B9400B", "#FFF5EA", "02  周车推演", "G3 / G4 拟接入"),
            ("#6733B7", "#F5F2FF", "03  风险选轨", "G3 / G4 拟共用"),
            ("#047857", "#ECFDF5", "04  闭环执行", "nuPlan 已接通")]
    left = [37, 331, 625, 919]
    width = 254
    for x,(col,light,title,sub) in zip(left, cols):
        f.box(x,92,width,512,light,col,8)
        f.box(x,92,width,80,col,r=6)
        f.box(x,157,width,16,col)
        f.mid(x+127,126,title,24,"white",700)
        f.mid(x+127,158,sub,20,"white",500)
    items = [
        [("nuPlan 观测","动态历史与静态物","道路、路线与灯态"),
         ("三流编码","ActorNet · LaneNet","StaticNet"),
         ("对称融合与解码","4 层 SFT · 初始 RPE","6 条 Bézier 候选")],
        [("冻结 G2 提议器","候选共用近邻索引","动态目标至多 8 个"),
         ("周车位置估计","G3 匀速外推","G4 动态 RPE 与 GRU"),
         ("预测窗口 4 s","每 0.5 s 更新一次","输出 8 步二维位置")],
        [("几何门控","车身是否越界","是否与障碍物相交"),
         ("通过者重排","风险、进度、舒适度","模仿对数先验"),
         ("输出一条轨迹","保留最高分候选","全拒绝时减速回退")],
        [("世界系后轴轨迹","保留真实当前状态","41 点 · 间隔 0.1 s"),
         ("LQR 跟踪","纵向加速度与转向率","运动学自行车模型"),
         ("更新交通场景","CLS-NR 日志回放","CLS-R 车辆响应")],
    ]
    for i,x in enumerate(left):
        col = cols[i][0]
        for j, (h,t,u) in enumerate(items[i]):
            y = 191+j*142
            f.box(x+10,y,234,112,"white",r=6)
            f.mid(x+127,y+32,h,23,col,700)
            f.mid(x+127,y+66,t,21)
            f.mid(x+127,y+96,u,21)
            if j<2:
                f.arrow([(x+127,y+114),(x+127,y+140)],col,2.4)
        if i<3:
            f.arrow([(x+244,533),(x+274,533),(x+274,248),(x+304,248)],cols[i+1][0],3)
    f.path([(164,588),(164,660),(348,660)],GREY,3,"9 6")
    f.box(348,620,496,80,BG,GREY,7,"9 6")
    f.mid(596,653,"G1 / G2 基线旁路",23,INK,700)
    f.mid(596,684,"取模仿置信度最高者，直接进入阶段 04",21,GREY)
    f.arrow([(844,660),(899,660),(899,533)],GREY,3,"9 6")
    f.circle(899,533,5,cols[3][0])
    f.arrow([(1046,588),(1046,733),(15,733),(15,248),(47,248)],cols[3][0],3)
    f.box(327,710,550,42,"white")
    f.mid(602,740,"10 Hz 反馈自车状态与交通观测，滚动重规划",22,cols[3][0],500)
    f.note("G1 屏蔽路线与灯态，G2 保留两者。G3 与 G4 只替换周车预测模块。G0 使用独立的 IDMPlanner。")
    f.save("03-architecture")


def rollout():
    f = Fig(571, "自车动作如何影响周车预测", "G4 设计示意   /   非实测轨迹")
    f.t(30,112,"同一初态，两条自车候选",25,INK,700)
    f.t(578,112,"同一目标，逐步更新相对位置",25,INK,700)
    f.line(543,94,543,484,LINE)
    for j,(title,px) in enumerate([("候选 A   减速",235),("候选 B   继续行驶",342)]):
        cy=206+j*184
        f.box(26,cy-66,487,135,BG,r=7)
        f.box(27,cy-4,485,52,"#DFE8EE")
        f.box(341,cy-65,52,133,"#DFE8EE")
        f.line(30,cy+23,507,cy+23,"white",2,"9 9")
        f.line(367,cy-64,367,cy+66,"white",2,"9 9")
        f.t(39,cy-30,title,22,INK,700)
        f.box(62,cy+10,44,24,"white",BLUE,4)
        f.arrow([(108,cy+22),(px-26,cy+22)],BLUE,3)
        f.box(px-22,cy+10,44,24,BLUE,r=4)
        f.line(px+7,cy+13,px+7,cy+30,"white",3)
        f.box(355,cy-58,24,44,TEAL,r=4)
        f.line(360,cy-28,374,cy-28,"white",3)
        f.line(356,cy-26,px,cy+10,WARM,3,"6 5")
        f.t(393,cy-28,"周车",20,TEAL,500)
        f.t(393,cy+29,"冲突区",20,GREY)
    f.t(35,497,"蓝色为自车，橙色虚线表示相对位置关系。",21,GREY)
    for i,(a,b) in enumerate([("计算动态相对位置编码","候选当前位姿与周车上一步位置"),
                              ("更新共享 GRU 的隐状态","输入相对位置编码与自车动作增量"),
                              ("预测周车下一位置","线性层回归场景坐标系下的二维坐标")]):
        yy = 145+i*121
        f.box(579,yy,493,91,SAND,r=6)
        f.t(599,yy+36,a,24,WARM,700)
        f.t(599,yy+71,b,21)
        if i<2:
            f.arrow([(825,yy+92),(825,yy+120)],WARM)
    f.arrow([(1073,433),(1114,433),(1114,191),(1073,191)], WARM,2.5,"6 5")
    f.box(1080,267,93,80,"white")
    f.mid(1124,298,"循环",21,AMBER,500)
    f.mid(1124,332,"8 步",21,AMBER,500)
    f.note("两条候选共享初始观测和推演参数。预测随候选变化只能说明模型对动作敏感，真实让行行为仍然未知。")
    f.save("04-rollout")


def legends(f, x, y, bars=False):
    for g, col in COLORS.items():
        if bars:
            f.box(x+3,y-7,40,14,col,r=2)
        elif g == "G1":
            f.line(x,y,x+46,y,col,4,"7 5")
            f.circle(x+23,y,5,"white",col,3)
        else:
            f.line(x,y,x+46,y,col,4)
            f.box(x+18,y-5,10,10,col)
        f.t(x+59,y+7,g+"-Full",20,col,700)
        x += 163


def training():
    f = Fig(510, "全量配对训练的逐轮变化", "训练种子 17   /   每组 14,712 次更新")
    legends(f,260,107)
    for j,(label,field) in enumerate([("训练总损失","loss"),("快验 Top-1 ADE / m","ade1024")]):
        xx=83+j*605
        f.t(xx-45,114,label,24,INK,700)
        x=lambda k: xx+42*k
        y=lambda v: 374-(v-.4)*102
        for v in [.5,1,1.5,2,2.5]:
            f.line(xx,y(v),xx+462,y(v),LINE,1.5)
            f.t(xx-14,y(v)+7,f"{v:.1f}",19,GREY,400,"end")
        for k in range(12):
            f.mid(x(k),404,k+1,19,GREY)
        for g, col in COLORS.items():
            pts=[(x(k),y(v)) for k,v in enumerate(DATA["training"][g][field])]
            f.path(pts,col,3.6,"9 6" if g=="G1" else "")
            for u,v in pts:
                if g=="G1":
                    f.circle(u,v,5,"white",col,3)
                else:
                    f.box(u-4.5,v-4.5,9,9,col)
        f.mid(xx+231,437,"训练轮次",20,GREY)
    f.note("每轮在固定的 1,024 帧上快验。两组均选中第 12 轮，随后在包含快验帧的 5,512 帧开发集上评估。")
    f.save("05-training")


def scores():
    f = Fig(677, "同一场景下的官方评分与有责碰撞", "3 场 × 2 种交通模式 × 2 组")
    legends(f,870,106,bars=True)
    for xx,txt in [(318,"总分 ↑"),(655,"路线进度分 ↑"),(1000,"有责碰撞对象数 ↓")]:
        f.mid(xx,152,txt,23,INK,700)
    for j,mode in enumerate(["NR","R"]):
        yy=175+223*j
        f.box(24,yy,92,205,PALE if j==0 else MINT,r=5)
        f.mid(70,yy+93,"CLS",22,INK,700)
        f.mid(70,yy+125,mode,23,INK,700)
        for i,scene in enumerate(["直行","左转","换道"]):
            y=yy+i*70+33
            f.t(132,y+7,scene,22,INK,500)
            for loc,g in enumerate(COLORS):
                c = DATA["official"][g][mode+"_S"+str(i+1)]
                h=y-12+loc*26
                for x0,field,maxv in [(216,"score",1),(549,"progress",1),(882,"faults",24)]:
                    val = c[field]
                    col = COLORS[g]
                    f.box(x0,h-7,199,14,"#E8EEF2",r=2)
                    f.box(x0,h-7,199*val/maxv,14,col,r=2)
                    if val == 0:
                        f.line(x0,h-7,x0,h+7,col,3)
                    f.t(x0+213,h+7,str(val) if field=="faults" else f"{val:.4f}",20,col,500)
            if i<2:
                f.line(130,y+36,1168,y+36,LINE,1.4)
    f.note("每行上方为 G1，下方为 G2。分数范围为 0 至 1，碰撞按同一场景内不同对象计数。所有零分均为有效评分。")
    f.save("06-scores")


def coverage():
    f = Fig(555, "相同输入下，候选覆盖与选轨表现如何变化", "固定 G1 快照与交通回放")
    legends(f,870,104,bars=True)
    f.line(592,130,592,477,LINE)
    pairs=DATA["paired"]
    for col,(label,desc,fields,d) in enumerate([
        ("候选覆盖率 ↑","分母为可完整检查的 4 s 窗口",["G1","G2"],"checked"),
        ("共同有解时的错选率 ↓","分母为两组都至少有一条候选通过的窗口",["wrong1","wrong2"],"both")]):
        off=col*588
        f.t(35+off,149,label,26,INK,700)
        f.t(35+off,185,desc,21,GREY)
        for row, mode in enumerate(["NR","R","合计"]):
            lines=[v for k,v in pairs.items() if mode=="合计" or k.startswith(mode+"_")]
            n=sum(r[d] for r in lines)
            y=246+row*93
            if row==2:
                f.box(off+24,y-43,557,87,BG,r=5)
            f.t(34+off,y+9,"CLS-"+mode if row<2 else mode,21,INK,700)
            for j,g in enumerate(COLORS):
                count=sum(r[fields[j]] for r in lines)
                value=count/n
                v=y-16+32*j
                f.box(137+off,v-8,227,16,"#E4EBEF",r=2)
                f.box(137+off,v-8,value*454,16,COLORS[g],r=2)
                f.t(380+off,v+7,f"{100*value:.1f}%",21,COLORS[g],700)
                f.t(563+off,v+7,f"{count} / {n}",20,GREY,400,"end")
    f.note("灰条满长表示 50%。900 个周期中有 240 个缺少完整后续观测。相邻窗口重叠，不能按独立场景解释。")
    f.save("07-coverage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--svg", action="store_true", help="also keep editable SVGs in source/svg/")
    ARGS = parser.parse_args()
    for plot in (case, flow, architecture, rollout, training, scores, coverage):
        plot()
