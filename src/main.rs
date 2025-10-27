use image::{GrayImage, Luma}; // 引入 image 库用于保存
use ndarray::{Array, Array1, Array2, Axis, s}; // 引入 ndarray 的核心类型和操作
use std::{cmp::min, f32::consts::PI, marker::PhantomData}; // 引入 PI

type PhantomImage = Array2<f32>;
type Sinogram = Array2<f32>;
type BackprojectionImage = Array2<f32>;

const IMAGE_WIDTH: usize = 256;
const IMAGE_HEIGHT: usize = 256;
const NUM_ANGLES: usize = 720;
const SOURCE_DISTANCE: f32 = IMAGE_WIDTH as f32 * 2.0;
// 探测器仓元数，理论上应大于图像对角线长度 sqrt(W^2+H^2)
const DETECTOR_BINS: usize = (IMAGE_WIDTH as f32 * 1.5) as usize;
// 探测器的物理范围中心点 +/- 这个值，应大致匹配图像大小
const DETECTOR_RANGE: f32 = IMAGE_WIDTH as f32 / 2.0 * 1.1;
#[derive(Clone, Copy, Debug, PartialEq)]
enum WindowType {
    RamLak, // 无窗
    Hann,   // 汉宁窗
            // 可以添加 Hamming, Cosine 等
}

fn create_phantom_image(width: usize, height: usize) -> PhantomImage {
    println!(
        "Creating phantom image with dimensions {}x{}",
        width, height
    );
    let mut phantom = PhantomImage::zeros((height, width));
    //创建简单的一个矩形
    let qua_width = width / 4;
    let qua_height = height / 4;
    for i in 0..width {
        if i < qua_width || i > width - qua_width {
            continue;
        }
        for j in 0..height {
            if j < qua_height || j > height - qua_height {
                continue;
            }
            phantom[[j, i]] = 1.0;
        }
    }

    // // 圆形
    // let half_width = width / 2;
    // let half_height = height / 2;
    // let radius = (min(half_height, half_width) / 2) as i32 + 5;
    // for y in 0..height {
    //     let rel_y = y as i32 - half_height as i32;
    //     for x in 0..width {
    //         let rel_x = x as i32 - half_height as i32;
    //         if rel_x * rel_x + rel_y * rel_y <= radius * radius {
    //             phantom[[y, x]] = 1.0;
    //         }
    //     }
    // }
    println!("Phantom created");
    phantom
}

fn project_fanbeam_once(
    phantom: &PhantomImage,
    beta: f32, // 源旋转角度
    detector_bins: usize,
    detector_range: f32, // 探测器半宽度 t_max
    distance: f32,       // 焦距 D
) -> Array1<f32> {
    let mut detector_row = Array1::<f32>::zeros(detector_bins);
    let (img_height, img_width) = phantom.dim();
    let center_y = (img_height as f32 - 1.0) / 2.0;
    let center_x = (img_width as f32 - 1.0) / 2.0;

    let detector_spacing = 2. * detector_range / detector_bins as f32;

    for y_idx in 0..img_height {
        for x_idx in 0..img_width {
            let pixel_value = phantom[[y_idx, x_idx]];
            if pixel_value > 1e-6 {
                let x = x_idx as f32 - center_x;
                let y = y_idx as f32 - center_y;

                let s_coord = x * beta.cos() + y * beta.sin(); // 垂直于源-中心连线的坐标
                let u_coord = -x * beta.sin() + y * beta.cos(); // 沿着源-中心连线的坐标

                // 2. 计算探测器物理坐标 t
                let t = if (distance - u_coord).abs() > 1e-6 {
                    // 避免除零
                    distance * s_coord / (distance - u_coord) // 相似三角形
                } else {
                    f32::NAN // 标记为无效
                };

                // 3. 映射到探测器 Bin 索引
                if !t.is_nan() {
                    let detector_pos_f = (t + detector_range) / detector_spacing;

                    // 边界检查 + 最近邻取整
                    if detector_pos_f >= 0.0 && detector_pos_f < detector_bins as f32 {
                        let bin_index = detector_pos_f.round() as usize;
                        // 再次边界检查 (防止 round 向上取整到 detector_bins)
                        if bin_index < detector_bins {
                            // 4. 累加像素值
                            detector_row[bin_index] += pixel_value;
                        }
                    }
                }
            }
        }
    }
    detector_row
}

fn project_fanbeam(
    phantom: &PhantomImage,
    num_angles: usize,
    detector_bins: usize,
    detector_range: f32,
    distance: f32, // 需要 distance (D)
) -> Sinogram {
    println!("Generating sinogram! In fanbeam!");
    let mut sino = Sinogram::zeros((num_angles, detector_bins));

    let angles = Array::linspace(0.0, 2.0 * PI, num_angles + 1); // 生成 num_angles+1 个点
    let angles = angles.slice(s![..num_angles]); // 取前面 num_angles 个点 [0, 2*PI)

    for (angle_idx, &beta) in angles.iter().enumerate() {
        let detector_row =
            project_fanbeam_once(phantom, beta, detector_bins, detector_range, distance);

        // 将计算好的投影行放入正弦图
        sino.row_mut(angle_idx).assign(&detector_row);
    }
    println!("Sinogram generated!");
    sino
}

fn backproject_fanbeam(
    sinogram: &Sinogram,
    img_height: usize,
    img_width: usize,
    detector_range: f32,
    distance: f32,
) -> BackprojectionImage {
    println!("Backprojecting, in fanbeam");
    let (num_angles, detector_bins) = sinogram.dim(); // 获取正弦图维度

    // 计算图像中心坐标 (用于将像素坐标转换为相对于中心的坐标)
    let center_y = (img_height as f32 - 1.0) / 2.0;
    let center_x = (img_width as f32 - 1.0) / 2.0;
    let angles = Array::linspace(0.0, 2.0 * PI, num_angles + 1);
    let angles = angles.slice(s![..num_angles]); // 使用 [0, 2*PI)

    let detector_spacing = (2.0 * detector_range) / detector_bins as f32;
    // 初始化一个全零的反投影图像
    let mut backprojection_img = BackprojectionImage::zeros((img_height, img_width));
    for (angle_idx, &beta) in angles.iter().enumerate() {
        let detector_row = sinogram.row(angle_idx);
        for y_idx in 0..img_height {
            for x_idx in 0..img_width {
                // 1. 计算像素相对于图像中心的坐标 (x, y)
                let x = x_idx as f32 - center_x;
                let y = y_idx as f32 - center_y;

                // 2. 计算该像素对应的 s_coord 和 u_coord
                //    (必须使用与投影时完全一致的坐标系定义！)
                //    假设源从 y 轴正向 (0, D) 开始逆时针旋转:
                let s_coord = x * beta.cos() + y * beta.sin();
                let u_coord = -x * beta.sin() + y * beta.cos();

                // 3. 计算该像素对应的探测器物理坐标 t
                let t = if (distance - u_coord).abs() > 1e-6 {
                    // 避免除零
                    distance * s_coord / (distance - u_coord)
                } else {
                    f32::NAN // 标记为无效
                };

                // 如果 t 有效 (即射线能到达探测器)
                if !t.is_nan() {
                    // 4. 将物理坐标 t 映射到探测器仓元的浮点数索引 detector_pos_f
                    let detector_pos_f = (t + detector_range) / detector_spacing;

                    // 5. 从 detector_row (滤波后的投影数据) 中插值获取值 v
                    let low_idx_f = detector_pos_f.floor();
                    let high_idx_f = detector_pos_f.ceil();
                    let frac = detector_pos_f - low_idx_f;
                    let low_idx = low_idx_f as isize;
                    let high_idx = high_idx_f as isize;
                    let mut interpolated_value = 0.0;

                    // 线性插值 (同之前)
                    if low_idx >= 0 && high_idx < detector_bins as isize {
                        interpolated_value = detector_row[low_idx as usize] * (1.0 - frac)
                            + detector_row[high_idx as usize] * frac;
                    } else if low_idx >= 0 && low_idx < detector_bins as isize {
                        interpolated_value = detector_row[low_idx as usize];
                    }

                    // 6. 计算反投影权重 1 / U^2
                    //    U = (D - u_coord) / D [cite: 1047-1050] (书中例题使用 U 而非 U^2，但Feldkamp推导常用 1/U^2 或类似形式)
                    //    我们先用书中例题推导出的 U = (D - u_coord) / D
                    let u_val = (distance - u_coord) / distance;
                    //    权重因子通常是 1 / L^2, L 是源到像素距离。 1/U^2 形式更常见。
                    //    L^2 = (sx - x)^2 + (sy - y)^2
                    //    Let's use the 1/U^2 weighting from Feldkamp-like derivations.
                    let weight = if u_val.abs() > 1e-6 {
                        1.0 / (u_val * u_val) // 使用 1/U^2 权重 [cite: 1062] (书中写的是 1/U^2，尽管例题推导不同)
                    } else {
                        0.0 // 避免除零
                    };

                    // 7. 将插值得到的值 v 乘以权重，并累加到反投影图像
                    backprojection_img[[y_idx, x_idx]] += interpolated_value * weight;
                }
            } // end x loop
        } // end y loop
    }

    backprojection_img
}

fn fbp_filter_fanbeam_convolution(
    sino: &Sinogram,
    kernel_size: usize,
    window: WindowType,   // 窗函数类型
    detector_range: f32,  // 探测器半宽度 t_max
    source_distance: f32, // 源到中心距离 D
) -> Sinogram {
    println!(
        "Applying Fan-Beam FBP filter using convolution with {:?} window...",
        window
    );
    let mut filtered_sino = sino.clone(); // 创建副本用于存储结果
    let detector_bins = sino.dim().1;
    let detector_spacing = (2.0 * detector_range) / detector_bins as f32; // delta_t

    // 1. 创建（可能加窗的）Ram-Lak 卷积核 (与平行光束相同)
    let kernel = create_fbp_kernel(kernel_size, window);
    println!(
        "FBP kernel created (size: {}, window: {:?})",
        kernel_size, window
    );

    // 2. 遍历 Sinogram 的每一行 (每个角度 beta 的投影 g(t, beta))
    for mut row in filtered_sino.axis_iter_mut(Axis(0)) {
        // --- A. 预加权 (Pre-weighting)  ---
        let mut weighted_row = row.to_owned(); // 创建可修改副本用于加权
        for (bin_idx, val) in weighted_row.iter_mut().enumerate() {
            // 计算当前 bin 中心对应的探测器坐标 t
            let t = (bin_idx as f32 + 0.5) * detector_spacing - detector_range;
            // 计算余弦权重 D / sqrt(D^2 + t^2)
            let weight = source_distance / (source_distance.powi(2) + t.powi(2)).sqrt();
            *val *= weight; // 应用权重
        }

        // --- B. 卷积 ---
        // 对 *加权后* 的数据进行一维卷积
        let filtered_row_data = convolve1d(&weighted_row, &kernel);

        // 将卷积结果写回 filtered_sino 的对应行
        row.assign(&filtered_row_data);
    }

    println!("Fan-Beam FBP filtering finished.");
    filtered_sino
}

fn project_once(
    phantom: &PhantomImage,
    angle: f32,
    detector_bins: usize,
    detector_range: f32,
) -> Array1<f32> {
    let mut detector_row = Array::zeros(detector_bins);
    let (img_height, img_width) = phantom.dim();
    let center_y = (img_height as f32 - 1.0) / 2.0;
    let center_x = (img_width as f32 - 1.0) / 2.0;
    let detector_spacing = (detector_range * 2.0) / detector_bins as f32;
    let cos_angle = angle.cos();
    let sin_angle = angle.sin();
    for y in 0..img_height {
        for x in 0..img_width {
            let pixel_value = phantom[[y, x]];
            if pixel_value > 1e-6 {
                let rel_x = x as f32 - center_x;
                let rel_y = y as f32 - center_y;
                let s = rel_x * cos_angle + rel_y * sin_angle;
                let detector_pos_f = (s + detector_range) / detector_spacing;
                if detector_pos_f >= 0.0 && detector_pos_f < detector_bins as f32 {
                    // 四舍五入到最近的整数索引
                    let bin_index = detector_pos_f.round() as usize;
                    // 再次检查，防止 round() 向上取整到 detector_bins
                    if bin_index < detector_bins {
                        detector_row[bin_index] += pixel_value;
                    }
                }
            }
        }
    }
    detector_row
}

fn project(
    phantom: &PhantomImage,
    num_angles: usize,
    detector_bins: usize,
    detector_range: f32,
) -> Sinogram {
    println!("Generating sinogram!");
    let mut sino = Sinogram::zeros((num_angles, detector_bins));
    let angles = Array::linspace(0.0, PI, num_angles);
    for (angle_idx, &theta) in angles.iter().enumerate() {
        // 调用新函数计算单个角度的投影
        let detector_row = project_once(phantom, theta, detector_bins, detector_range);

        // 将计算好的投影行放入正弦图
        sino.row_mut(angle_idx).assign(&detector_row);
    }
    println!("Sinogram generated!");
    sino
}

fn backproject(
    sinogram: &Sinogram,
    img_height: usize,
    img_width: usize,
    detector_range: f32,
) -> BackprojectionImage {
    println!("Performing backprojection...");
    let (num_angles, detector_bins) = sinogram.dim(); // 获取正弦图维度

    // 计算图像中心坐标 (用于将像素坐标转换为相对于中心的坐标)
    let center_y = (img_height as f32 - 1.0) / 2.0;
    let center_x = (img_width as f32 - 1.0) / 2.0;

    // 初始化一个全零的反投影图像
    let mut backprojection_img = BackprojectionImage::zeros((img_height, img_width));

    // 定义用于迭代的角度 (与投影时使用的角度相同)
    let angles = Array::linspace(0.0, PI, num_angles); // 0 到 PI (180度)

    // 计算探测器每个仓元的物理宽度
    let detector_spacing = (2.0 * detector_range) / detector_bins as f32;

    // --- 核心反投影循环 ---
    // 遍历每一个投影角度
    for (angle_idx, &theta) in angles.iter().enumerate() {
        let cos_theta = theta.cos();
        let sin_theta = theta.sin();
        // 获取当前角度对应的投影数据 (Sinogram 的一行)
        let detector_row = sinogram.row(angle_idx);

        // 遍历要重建图像的每一个像素 (y, x)
        for y in 0..img_height {
            for x in 0..img_width {
                // 1. 计算像素相对于图像中心的坐标
                let rel_x = x as f32 - center_x;
                let rel_y = y as f32 - center_y;

                // 2. 计算该像素对应的探测器物理坐标 s
                // 这是将图像空间点 (rel_x, rel_y) 投影回探测器轴上的操作
                let s = rel_x * cos_theta + rel_y * sin_theta;

                // 3. 将物理坐标 s 映射到探测器仓元的浮点数索引 detector_pos_f
                // s = -detector_range 对应索引 0
                // s = +detector_range 对应索引 detector_bins
                let detector_pos_f = (s + detector_range) / detector_spacing;

                // 4. 从 detector_row 中插值获取 s 位置的值 v
                // 使用线性插值，因为它比最近邻更平滑
                let low_idx_f = detector_pos_f.floor(); // 向下取整得到左侧索引的浮点表示
                let high_idx_f = detector_pos_f.ceil(); // 向上取整得到右侧索引的浮点表示
                let frac = detector_pos_f - low_idx_f; // 计算距离左侧索引的小数部分

                // 将浮点索引转换为 usize 索引，并进行边界检查
                let low_idx = low_idx_f as isize; // 先转为有符号整数，便于检查负数
                let high_idx = high_idx_f as isize;

                let mut interpolated_value = 0.0;

                // 检查插值所需的两个索引是否都在有效范围内 [0, detector_bins - 1]
                if low_idx >= 0 && high_idx < detector_bins as isize {
                    let low_idx_usize = low_idx as usize;
                    let high_idx_usize = high_idx as usize;
                    // 执行线性插值: value = left_value * (1 - frac) + right_value * frac
                    interpolated_value = detector_row[low_idx_usize] * (1.0 - frac)
                        + detector_row[high_idx_usize] * frac;
                } else if low_idx >= 0 && low_idx < detector_bins as isize {
                    // 如果 high_idx 越界，或者 s 正好落在整数索引上 (frac=0)，
                    // 并且 low_idx 在界内，则直接取 low_idx 的值 (简化边界处理)
                    interpolated_value = detector_row[low_idx as usize];
                }
                // (如果 low_idx 也越界，interpolated_value 保持为 0)

                // 5. 将插值得到的值 v 累加到反投影图像的对应像素上
                // 这就是“涂抹”或“撒种子”的过程
                backprojection_img[[y, x]] += interpolated_value;
            }
        }
        // (内层像素循环结束)
    }
    // (外层角度循环结束)

    if num_angles > 0 {
        backprojection_img /= num_angles as f32;
    }

    println!("Backprojection finished.");
    // 返回最终的反投影图像
    backprojection_img
}

fn main() {
    let phantom = create_phantom_image(IMAGE_HEIGHT, IMAGE_WIDTH);
    save_as_gray_image(&phantom, "./output/output_phantom.png");

    let sino_fan = project_fanbeam(
        &phantom,
        NUM_ANGLES,
        DETECTOR_BINS,
        DETECTOR_RANGE,
        SOURCE_DISTANCE,
    );
    save_as_gray_image(&sino_fan, "./output/output_sino_fanbeam.png");

    // 应用扇形束 FBP 滤波 (例如，使用 Hann 窗减少伪影)
    let kernel_size = DETECTOR_BINS / 2 * 2 + 1;
    let filtered_sino_fan = fbp_filter_fanbeam_convolution(
        &sino_fan,
        kernel_size,
        WindowType::Hann, // 推荐使用窗函数
        DETECTOR_RANGE,
        SOURCE_DISTANCE,
    );
    save_as_gray_image(
        &filtered_sino_fan,
        "./output/output_sino_filtered_fanbeam.png",
    );

    // 使用滤波后的扇形束数据进行反投影
    let backprojected_image_fan = backproject_fanbeam(
        &filtered_sino_fan, // 使用滤波后的数据
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
        DETECTOR_RANGE,
        SOURCE_DISTANCE,
    );
    save_as_gray_image(
        &backprojected_image_fan,
        "./output/output_backprojected_filtered_fanbeam.png", // FBP 重建结果
    );

    println!("--- CT Simulation Finished ---");
}

fn save_as_gray_image(arr: &Array2<f32>, filename: &str) {
    let mut min_val = f32::MAX;
    let mut max_val = f32::MIN;
    for &val in arr.iter() {
        if val < min_val {
            min_val = val;
        }
        if val > max_val {
            max_val = val;
        }
    }
    let range = max_val - min_val;
    let scale = if range.abs() > 1e-6 {
        255.0 / range
    } else {
        0.0
    };
    let (height, width) = arr.dim();
    let mut imgbuf = GrayImage::new(width as u32, height as u32);
    for (y, row) in arr.axis_iter(Axis(0)).enumerate() {
        for (x, &pixel) in row.iter().enumerate() {
            let normalized_pixel = ((pixel - min_val) * scale).max(0.0).min(255.0) as u8;
            imgbuf.put_pixel(x as u32, y as u32, Luma([normalized_pixel]));
        }
    }
    match imgbuf.save(filename) {
        Ok(_) => println!("Image saved to {}", filename),
        Err(e) => eprintln!("Error saving image: {}", e),
    }
}

fn create_fbp_kernel(kernel_size: usize, window: WindowType) -> Array1<f32> {
    assert!(kernel_size % 2 == 1, "Kernel size must be odd");
    let center = kernel_size / 2;
    let mut kernel = Array1::<f32>::zeros(kernel_size);
    let n_max = center as f32;
    for i in 0..kernel_size {
        let n = i as isize - center as isize;
        let n_f32 = n as f32;
        let ram_lak_val = if n == 0 {
            1.0 / 4.0
        } else if n % 2 == 0 {
            0.0
        } else {
            -1.0 / (n_f32.powi(2) * PI.powi(2))
        };
        let window_val = match window {
            WindowType::RamLak => 1.0,
            WindowType::Hann => {
                if n_max > 0.0 {
                    0.5 * (1.0 + (PI * n_f32 / n_max).cos())
                } else {
                    1.0
                }
            }
        };
        kernel[i] = ram_lak_val * window_val;
    }
    kernel
}

fn convolve1d(data: &Array1<f32>, kernel: &Array1<f32>) -> Array1<f32> {
    let data_len = data.len();
    let kernel_len = kernel.len();
    assert!(kernel_len % 2 == 1, "Kernel length must be odd");
    let kernel_center = kernel_len / 2;
    let mut result = Array1::<f32>::zeros(data_len);
    for n in 0..data_len {
        let mut sum = 0.0;
        for k_idx in 0..kernel_len {
            let k = k_idx as isize - kernel_center as isize;
            let input_idx = n as isize - k;
            if input_idx >= 0 && input_idx < data_len as isize {
                sum += data[input_idx as usize] * kernel[k_idx];
            }
        }
        result[n] = sum;
    }
    result
}

fn fbp_filter_convolution(sino: &Sinogram, kernel_size: usize) -> Sinogram {
    println!("Applying FBP filter using convolution...");
    let mut filtered_sino = sino.clone(); // 创建一个副本用于存储结果

    // 1. 创建卷积核
    let kernel = create_fbp_kernel(kernel_size, WindowType::RamLak);
    println!("Ram-Lak kernel created (size: {})", kernel_size);

    // 2. 遍历 Sinogram 的每一行 (每个角度的投影)
    // 使用 axis_iter_mut 获取可变的行视图
    for mut row in filtered_sino.axis_iter_mut(Axis(0)) {
        // 对当前行进行一维卷积
        // 注意：convolve1d 需要拥有所有权的 Array1 或切片，所以先 to_owned()
        let filtered_row_data = convolve1d(&row.to_owned(), &kernel);
        // 将卷积结果写回 filtered_sino 的对应行
        row.assign(&filtered_row_data);
    }

    println!("FBP filtering finished.");
    filtered_sino
}
