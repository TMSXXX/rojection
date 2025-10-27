use image::{GrayImage, Luma}; // 引入 image 库用于保存
use ndarray::{Array, Array1, Array2, Axis, s}; // 引入 ndarray 的核心类型和操作
use std::{cmp::min, f32::consts::PI, marker::PhantomData}; // 引入 PI

type PhantomImage = Array2<f32>;
type Sinogram = Array2<f32>;
type BackprojectionImage = Array2<f32>;

const IMAGE_WIDTH: usize = 256;
const IMAGE_HEIGHT: usize = 256;
const NUM_ANGLES: usize = 720;
// 探测器仓元数，理论上应大于图像对角线长度 sqrt(W^2+H^2)
const DETECTOR_BINS: usize = (IMAGE_WIDTH as f32 * 1.5) as usize;
// 探测器的物理范围中心点 +/- 这个值，应大致匹配图像大小
const DETECTOR_RANGE: f32 = IMAGE_WIDTH as f32 / 2.0 * 1.1;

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
    sino
}

fn create_ram_lak_kernel(kernel_size: usize) -> Array1<f32> {
    assert!(kernel_size % 2 == 1, "Kernel size must be odd");
    let center = kernel_size / 2; // 中心索引
    let mut kernel = Array1::<f32>::zeros(kernel_size);

    for i in 0..kernel_size {
        let n = i as isize - center as isize; // 相对中心的索引 n
        if n == 0 {
            kernel[i] = 1.0 / 4.0; // h(0) = 1/4 [cite: 775-776]
        } else if n % 2 == 0 {
            kernel[i] = 0.0; // h(n) = 0 for non-zero even n [cite: 778]
        } else {
            // h(n) = -1 / (n^2 * pi^2) for odd n [cite: 781-783]
            kernel[i] = -1.0 / ((n as f32).powi(2) * PI.powi(2));
        }
    }
    kernel
}

fn convolve1d(data: &Array1<f32>, kernel: &Array1<f32>) -> Array1<f32> {
    let data_len = data.len();
    let kernel_len = kernel.len();
    assert!(
        kernel_len % 2 == 1,
        "Kernel length must be odd for convolution"
    );
    let kernel_center = kernel_len / 2;

    let mut result = Array1::<f32>::zeros(data_len);

    // 遍历输出数组的每个点 n
    for n in 0..data_len {
        let mut sum = 0.0;
        // 遍历卷积核的每个点 k_idx (对应核索引)
        for k_idx in 0..kernel_len {
            // 计算卷积核相对中心的索引 k
            let k = k_idx as isize - kernel_center as isize;
            // 计算输入数据中对应的索引 input_idx = n - k
            let input_idx = n as isize - k;

            // 处理边界 (零填充 Zero Padding)
            if input_idx >= 0 && input_idx < data_len as isize {
                // (p * h)(n) = sum_k p(n-k) * h(k)
                // 或者等价地 sum_k p(k) * h(n-k)
                // 这里我们用 sum_k data[input_idx] * kernel[k_idx]
                sum += data[input_idx as usize] * kernel[k_idx];
            }
            // (如果 input_idx 越界，相当于乘以 0，不累加)
        }
        result[n] = sum;
    }
    result
}

fn fbp_filter_convolution(sino: &Sinogram, kernel_size: usize) -> Sinogram {
    println!("Applying FBP filter using convolution...");
    let mut filtered_sino = sino.clone(); // 创建一个副本用于存储结果

    // 1. 创建卷积核
    let kernel = create_ram_lak_kernel(kernel_size);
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

fn main() {
    let phantom = create_phantom_image(IMAGE_HEIGHT, IMAGE_WIDTH);
    save_as_gray_image(&phantom, "./output/output_phantom.png");
    let sino = project(&phantom, NUM_ANGLES, DETECTOR_BINS, DETECTOR_RANGE);
    save_as_gray_image(&sino, "./output/output_sino.png");
    let backprojected_image = backproject(&sino, IMAGE_HEIGHT, IMAGE_WIDTH, DETECTOR_RANGE);
    save_as_gray_image(&backprojected_image, "./output/output_backprojected.png");
    let kernel_size = DETECTOR_BINS / 2 * 2 + 1;
    let sino = fbp_filter_convolution(&sino, kernel_size);
    save_as_gray_image(&sino, "./output/output_sino_filtered.png");
    let backprojected_image = backproject(&sino, IMAGE_HEIGHT, IMAGE_WIDTH, DETECTOR_RANGE);
    save_as_gray_image(
        &backprojected_image,
        "./output/output_backprojected_filtered.png",
    );
    println!("--- CT Simulation Finished ---");
}
