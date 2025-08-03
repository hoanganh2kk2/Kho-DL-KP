import os
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------
# TẠO THƯ MỤC LƯU ẢNH KẾT QUẢ
# ----------------------------
os.makedirs("static", exist_ok=True)

# ----------------------------
# 1. ĐỌC & TIỀN XỬ LÝ DỮ LIỆU
# ----------------------------

print("Đang đọc dữ liệu...")

orders = pd.read_csv('orders.csv')
order_products = pd.read_csv('order_products__prior.csv')
products = pd.read_csv('products.csv')

df = order_products.merge(orders, on='order_id')
df = df.merge(products[['product_id', 'product_name']], on='product_id')
df = df[['order_id', 'user_id', 'product_name']]
df.dropna(inplace=True)

# Giới hạn đơn hàng để phù hợp laptop 
df = df[df['order_id'] < 50000]

# ----------------------------
# 2. LUẬT KẾT HỢP - Apriori
# ----------------------------

print("Đang xử lý luật kết hợp...")

# Lọc 500 sản phẩm phổ biến nhất để giảm chiều dữ liệu
top_products = df['product_name'].value_counts().nlargest(500).index
df_apriori = df[df['product_name'].isin(top_products)]

# Chuẩn bị dữ liệu kiểu giỏ hàng: order_id × product_name
basket = (
    df_apriori.groupby(['order_id', 'product_name'])['product_name']
    .count().unstack().fillna(0)
    .astype(bool).astype(int)  
)

frequent_items = apriori(basket, min_support=0.01, use_colnames=True)
rules = association_rules(frequent_items, metric="lift", min_threshold=1.0)

print("=== LUẬT KẾT HỢP ===")
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']])

# ----------------------------
# 3. PHÂN CỤM NGƯỜI DÙNG - KMeans
# ----------------------------

print("Đang phân cụm người dùng...")

# Lọc top 300 sản phẩm để giảm ma trận người dùng × sản phẩm
top_products_cluster = df['product_name'].value_counts().nlargest(300).index
df_cluster = df[df['product_name'].isin(top_products_cluster)]

user_product = (
    df_cluster.groupby(['user_id', 'product_name'])['product_name']
    .count().unstack().fillna(0)
)

# Chuẩn hóa dữ liệu
scaler = StandardScaler()
scaled_data = scaler.fit_transform(user_product)

# ----------------------------
# 4. VẼ BIỂU ĐỒ ELBOW
# ----------------------------

print("Vẽ biểu đồ Elbow...")

inertia = []
K_range = range(1, 11)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
    kmeans.fit(scaled_data)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(6, 4))
plt.plot(K_range, inertia, marker='o')
plt.title('Elbow Method for Optimal k')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.xticks(K_range)
plt.tight_layout()
plt.savefig('static/elbow_chart.png')
plt.close()

# ----------------------------
# 5. ÁP DỤNG KMeans PHÂN CỤM
# ----------------------------

kmeans = KMeans(n_clusters=4, random_state=42, n_init='auto')
user_product['Cluster'] = kmeans.fit_predict(scaled_data)

print("\n=== PHÂN CỤM NGƯỜI DÙNG ===")
print(user_product[['Cluster']])
print("\n=== SỐ LƯỢNG MỖI CỤM ===")
print(user_product['Cluster'].value_counts())

# ----------------------------
# 6. BIỂU ĐỒ PHÂN TÍCH KẾT QUẢ
# ----------------------------

print("Vẽ biểu đồ...")

# Barplot số lượng người dùng mỗi cụm
plt.figure(figsize=(6, 4))
sns.countplot(x='Cluster', data=user_product.reset_index())
plt.title('Số lượng người dùng theo cụm')
plt.xlabel('Cụm')
plt.ylabel('Số người dùng')
plt.tight_layout()
plt.savefig('static/cluster_barplot.png')
plt.close()

# Heatmap: tần suất mua top sản phẩm theo cụm
top_20_products = df['product_name'].value_counts().head(20).index
heatmap_data = user_product[top_20_products].groupby(user_product['Cluster']).mean()

plt.figure(figsize=(10, 6))
sns.heatmap(heatmap_data, cmap='YlGnBu', annot=True, fmt=".1f")
plt.title('Heatmap: Mức độ mua 20 sản phẩm phổ biến theo cụm')
plt.xlabel('Sản phẩm')
plt.ylabel('Cụm')
plt.tight_layout()
plt.savefig('static/heatmap_top20.png')
plt.close()

# ----------------------------
# 7. LƯU FILE KẾT QUẢ
# ----------------------------

rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].to_csv('luat_ket_hop.csv', index=False)
user_product[['Cluster']].to_csv('phan_cum_nguoi_dung.csv')

print("\n Đã lưu tất cả kết quả và biểu đồ vào thư mục static/")
 