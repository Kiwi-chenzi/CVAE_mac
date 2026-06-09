## 主程序
import time
import tables
import numpy as np
import warnings
from FFX import model_process, predict
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.gaussian_process.kernels import Matern, RBF, ConstantKernel as C
from tqdm import tqdm  # 进度条可选
from sklearn.decomposition import PCA
from plot import plot
import os


# 文件路径
HDF5_FILE = "output_compressed.h5"
TARGET_KEYS = ["Effstr", "density"]  # 可根据需求选择一个或两个目标变量
TARGET_VARIABLE = "density"  # 修改此项切换目标变量
NP = 120 * 120 * 120  # 每个样本的数据维度
regression_method = "FFX"  # 选择 "GPR" 或 "FFX"
OUTPUT_FOLDER =regression_method + TARGET_VARIABLE + "_Result"
OUTPUT_PLOT = True

##################################设置工况#################################################3
# 所有工况
thickness_all = np.round(np.arange(1.0, 3.01, 0.1), 1)  # 1.0 到 3.0
angle_all = np.arange(0, 31, 1)  # 0 到 30

# 测试集工况（插值，不含边界）
thickness_test = np.round(np.arange(1.1, 2.91, 0.2), 1)  # 1.1, 1.3, ..., 2.9
angle_test = np.arange(5, 26, 5)  # 5, 10, ..., 25

# 构造测试集
test_cases = [(t, a) for t in thickness_test for a in angle_test]
all_cases = [(t, a) for t in thickness_all for a in angle_all]
train_cases = [case for case in all_cases if case not in test_cases]

print(f"测试集共 {len(test_cases)} 个工况")
print(f"训练集共 {len(train_cases)} 个工况")

# 用于归一化
def normalize(x, min_val, max_val):
    return (x - min_val) / (max_val - min_val)

thickness_min, thickness_max = thickness_all.min(), thickness_all.max()
angle_min, angle_max = angle_all.min(), angle_all.max()

# 生成归一化后的输入变量矩阵
train_inputs = np.array([[normalize(t, thickness_min, thickness_max),
                        normalize(a, angle_min, angle_max)] for t, a in train_cases])
test_inputs = np.array([[normalize(t, thickness_min, thickness_max),
                          normalize(a, angle_min, angle_max)] for t, a in test_cases])


#########################################加载数据###########################################
# 加载数据
with tables.open_file(HDF5_FILE, 'r') as f:
    train_data = []
    test_data = []
    for t, a in tqdm(train_cases, desc="读取训练集数据"):
        group_name = f"HVIthickness{t:.1f}degree{int(a):02d}"
        dataset = getattr(f.root, group_name)
        target_data = getattr(dataset, TARGET_VARIABLE)[()].flatten()
        train_data.append(target_data)

    for t, a in tqdm(test_cases, desc="读取测试集数据"):
        group_name = f"HVIthickness{t:.1f}degree{int(a):02d}"
        dataset = getattr(f.root, group_name)
        target_data = getattr(dataset, TARGET_VARIABLE)[()].flatten()
        test_data.append(target_data)


# 转为 NumPy 矩阵
data_train = np.array(train_data)  # (574, NP)
data_test = np.array(test_data)  # (77, NP)

warnings.filterwarnings("ignore", category=UserWarning)


# 主流程
start_time = time.time()
print("开始处理...")
print("TARGET_DATASET:", TARGET_VARIABLE + "\nregression_method", regression_method)

print("Has NaN:", np.any(np.isnan(data_train)))
print("Has inf:", np.any(np.isinf(data_train)))

k = 10
pca = PCA(n_components=k, svd_solver='auto', random_state=42)
score = pca.fit_transform(data_train)

explained_ratio = pca.explained_variance_ratio_
cumulative_ratio = np.cumsum(explained_ratio)

print("前10个主成分的能量保持率:")
for i in range(k):
    print(f"主成分 {i+1}: {explained_ratio[i]:.6f}, 累计: {cumulative_ratio[i]:.6f}")


newY = np.zeros((len(test_inputs), score.shape[1]))


if regression_method == "GPR":
    print(f"    执行高斯过程回归...")
    gpr_start_time = time.time()
    for jj in range(score.shape[1]):
        gpr = GaussianProcessRegressor(
            kernel=C(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
        )
        gpr.fit(train_inputs, score[:, jj])
        newY[:, jj] = gpr.predict(test_inputs)
    gpr_end_time = time.time()
    gpr_time = gpr_end_time - gpr_start_time
    print(f"    高斯过程回归 完成，耗时 {gpr_time:.2f} 秒")

elif regression_method == "FFX":
    print(f"    执行 FFX 过程回归...")
    ffx_time = 0
    for jj in range(score.shape[1]):
        ffx_start_train_time = time.time()
        coef, mapping = model_process(train_inputs, score[:, jj], 0.2)
        print("coef系数是:", coef)
        for key, value in mapping.items():
            print(f"{key}: {value}")
        print("非零项如下：")
        for key, c in zip(mapping.keys(), coef):
            if np.abs(c) > 1e-12:
                print(f"{c:.6f} × {mapping[key]}")
        print("#################################################################################"
              "#################################################################################")
        ffx_start_time = time.time()
        newY[:, jj] = predict(coef, mapping, test_inputs)
        ffx_end_time = time.time()
        ffx_time += ffx_end_time - ffx_start_time
    print(f"    FFX 过程回归 完成，耗时 {ffx_time:.2f} 秒")


# 重构预测结果
Data_rctY = pca.inverse_transform(newY)
predicted = Data_rctY.reshape(len(test_inputs), NP)
true_values = data_test


# 计算评价指标
y_true = true_values.flatten()
y_pred = predicted.flatten()


# 增加所需导入
import vtk
from vtk.util import numpy_support

# 新增函数：保存为 .vti 文件（Paraview 可读取）
def save_to_vti(data_array, filename, bounds, grid_size=(120, 120, 120)):
    nx, ny, nz = grid_size
    x_min, x_max, y_min, y_max, z_min, z_max = bounds

    # 创建网格
    imageData = vtk.vtkImageData()
    imageData.SetDimensions(nx, ny, nz)
    imageData.SetSpacing((x_max - x_min) / (nx - 1),
                         (y_max - y_min) / (ny - 1),
                         (z_max - z_min) / (nz - 1))
    imageData.SetOrigin(x_min, y_min, z_min)

    # 将 NumPy 数据转换为 VTK array
    flat_array = data_array.flatten(order='C')  # Fortran 顺序保证空间一致
    vtk_array = numpy_support.numpy_to_vtk(flat_array, deep=True, array_type=vtk.VTK_FLOAT)
    vtk_array.SetName("predicted_density")  # 设置字段名称

    # 加入到 imageData
    imageData.GetPointData().SetScalars(vtk_array)

    # 写入文件
    writer = vtk.vtkXMLImageDataWriter()
    writer.SetFileName(filename)
    writer.SetInputData(imageData)
    writer.Write()

# 设置空间边界和网格大小
margin = 0.0005
bounds = [-0.02 - margin, 0.02 + margin,
          -0.02 - margin, 0.02 + margin,
          -0.0015 - margin, 0.0015 + margin]
grid_size = (120, 120, 120)

# 保存为 .vti 文件
output_vti_dir = os.path.join(OUTPUT_FOLDER, "VTI")
os.makedirs(output_vti_dir, exist_ok=True)

print("\n保存预测结果为 .vti 格式...")

for i, (thk, ang) in enumerate(test_cases):
    vol_data = predicted[i].reshape(grid_size)
    filename = os.path.join(output_vti_dir, f"thickness{thk:.1f}_angle{int(ang):02d}.vti")
    save_to_vti(vol_data, filename, bounds, grid_size)

print(f".vti 文件已保存至: {output_vti_dir}")
