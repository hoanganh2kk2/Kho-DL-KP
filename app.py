
from flask import Flask, render_template, request
import pandas as pd
import re

app = Flask(__name__)

# ----------------------------
# 1. ĐỌC FILE KẾT QUẢ
# ----------------------------
def parse_frozenset(text):
    items = re.findall(r"'(.*?)'", text)
    return set(items)

rules = pd.read_csv('luat_ket_hop.csv')
rules['antecedents'] = rules['antecedents'].apply(parse_frozenset)
rules['consequents'] = rules['consequents'].apply(parse_frozenset)

clusters = pd.read_csv('phan_cum_nguoi_dung.csv')

# ----------------------------
# 2. TRANG CHỦ
# ----------------------------
cluster_descriptions = {
    0: "Nhóm mua nhiều thực phẩm organic (rau, trái cây)",
    1: "Nhóm mua chủ yếu đồ đông lạnh và ăn nhanh",
    2: "Nhóm mua đa dạng sản phẩm, mua đều nhiều loại",
    3: "Nhóm khách hàng mới hoặc mua ít sản phẩm"
}

@app.route('/', methods=['GET', 'POST'])
def index():
    goi_y = None
    sp = None
    cum = None
    uid = None

    if request.method == 'POST':
        sp = request.form.get('sanpham')
        uid = request.form.get('userid')

        if sp:
            ketqua = rules[rules['antecedents'].apply(lambda x: sp in x)]
            goi_y = set()
            for items in ketqua['consequents']:
                goi_y.update(items)

        if uid:
            try:
                cluster = int(clusters[clusters['user_id'] == int(uid)]['Cluster'].values[0])
                cum = cluster
            except:
                cum = 'Không tìm thấy'

    return render_template('index.html', goi_y=goi_y, sp=sp, uid=uid, cum=cum)

if __name__ == '__main__':
    app.run(debug=True)
