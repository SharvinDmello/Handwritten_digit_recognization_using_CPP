#include <array>
#include <fstream>
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <stdexcept>
#include <cstring>
#include <cmath>

#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>

// True if two boxes are pieces of one broken character: stacked on top of each
// other (or overlapping) with almost no vertical gap between them.
static bool same_character(const cv::Rect& a, const cv::Rect& b) {
    int overlap_x = std::min(a.br().x, b.br().x) - std::max(a.x, b.x);
    if (2 * overlap_x < std::min(a.width, b.width)) return false;

    int gap_y = std::max(a.y, b.y) - std::min(a.br().y, b.br().y);
    int max_gap = std::max(2, static_cast<int>(0.15 * std::max(a.height, b.height)));
    return gap_y <= max_gap;
}

static void merge_broken_characters(std::vector<cv::Rect>& boxes) {
    bool merged = true;
    while (merged) {
        merged = false;
        for (size_t i = 0; i < boxes.size(); ++i) {
            for (size_t j = i + 1; j < boxes.size();) {
                if (same_character(boxes[i], boxes[j])) {
                    boxes[i] |= boxes[j];
                    boxes.erase(boxes.begin() + j);
                    merged = true;
                } else {
                    ++j;
                }
            }
        }
    }
}

// Returns character boxes grouped into text lines, top to bottom, left to right.
std::vector<std::vector<cv::Rect>> extract_lines_from_binary(const cv::Mat& bin_img) {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(bin_img, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    std::vector<cv::Rect> boxes;
    for (const auto& c : contours) {
        cv::Rect r = cv::boundingRect(c);
        if (r.area() >= 4) boxes.push_back(r);  // ignore single-pixel noise
    }
    merge_broken_characters(boxes);

    // Filter on height only: a handwritten "1" can be just 2-4 pixels wide.
    int tallest = 0;
    for (const auto& r : boxes) tallest = std::max(tallest, r.height);
    int min_height = std::max(5, tallest / 4);
    boxes.erase(
        std::remove_if(boxes.begin(), boxes.end(),
                       [&](const cv::Rect& r) { return r.height < min_height; }),
        boxes.end());

    auto center_y = [](const cv::Rect& r) { return r.y + r.height / 2; };
    std::sort(boxes.begin(), boxes.end(), [&](const cv::Rect& a, const cv::Rect& b) {
        return center_y(a) < center_y(b);
    });

    std::vector<std::vector<cv::Rect>> lines;
    for (const auto& r : boxes) {
        // Same line if this box's center is within the previous box's height.
        if (lines.empty() || center_y(r) >= lines.back().back().br().y) {
            lines.emplace_back();
        }
        lines.back().push_back(r);
    }
    for (auto& line : lines) {
        std::sort(line.begin(), line.end(),
                  [](const cv::Rect& a, const cv::Rect& b) { return a.x < b.x; });
    }
    return lines;
}

// One label per line, in the model's output order.
std::vector<std::string> load_labels(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Failed to open classes file: " + path);

    std::vector<std::string> labels;
    std::string label;
    while (file >> label) labels.push_back(label);
    return labels;
}

// MNIST-style preprocess: scale longest side to 20px, then place the digit in 28x28
// so its center of mass (not its bounding box) is centered, as MNIST does.
std::vector<float> preprocess_char(const cv::Mat& roi_gray_in) {
    cv::Mat roi_gray;

    if (roi_gray_in.channels() == 3) {
        cv::cvtColor(roi_gray_in, roi_gray, cv::COLOR_BGR2GRAY);
    } else {
        roi_gray = roi_gray_in.clone();
    }
    if (roi_gray.type() != CV_8U) {
        roi_gray.convertTo(roi_gray, CV_8U);
    }

    cv::Mat bin;
    cv::threshold(roi_gray, bin, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);

    std::vector<cv::Point> pts;
    cv::findNonZero(bin, pts);
    if (pts.empty()) {
        return std::vector<float>(1 * 1 * 28 * 28, 0.0f);
    }

    cv::Rect bbox = cv::boundingRect(pts);
    cv::Mat digit = bin(bbox);

    int h = digit.rows;
    int w = digit.cols;

    int new_h, new_w;
    if (h > w) {
        new_h = 20;
        new_w = static_cast<int>(std::round(w * (20.0 / h)));
    } else {
        new_w = 20;
        new_h = static_cast<int>(std::round(h * (20.0 / w)));
    }
    if (new_w <= 0) new_w = 1;
    if (new_h <= 0) new_h = 1;

    cv::Mat resized;
    cv::resize(digit, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_AREA);

    cv::Mat canvas_float = cv::Mat::zeros(28, 28, CV_32F);

    cv::Moments m = cv::moments(resized);
    int x = (28 - new_w) / 2;
    int y = (28 - new_h) / 2;
    if (m.m00 > 0) {
        x = std::clamp(cvRound(14.0 - m.m10 / m.m00), 0, 28 - new_w);
        y = std::clamp(cvRound(14.0 - m.m01 / m.m00), 0, 28 - new_h);
    }

    cv::Mat roi_canvas = canvas_float(cv::Rect(x, y, new_w, new_h));

    cv::Mat resized_float;
    resized.convertTo(resized_float, CV_32F, 1.0f / 255.0f);
    resized_float.copyTo(roi_canvas);

    std::vector<float> tensor(1 * 1 * 28 * 28);
    std::memcpy(tensor.data(), canvas_float.data, 28 * 28 * sizeof(float));
    return tensor;
}

size_t infer_class(
    Ort::Session& session,
    Ort::MemoryInfo& memory_info,
    const std::vector<float>& input_tensor_values,
    size_t num_labels
) {
    std::array<int64_t, 4> input_shape = {1, 1, 28, 28};

    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info,
        const_cast<float*>(input_tensor_values.data()),
        input_tensor_values.size(),
        input_shape.data(),
        input_shape.size()
    );

    const char* input_names[] = {"input"};
    const char* output_names[] = {"logits"};

    auto output_tensors = session.Run(
        Ort::RunOptions{nullptr},
        input_names,
        &input_tensor,
        1,
        output_names,
        1
    );

    size_t num_classes = output_tensors[0].GetTensorTypeAndShapeInfo().GetElementCount();
    if (num_classes != num_labels) {
        throw std::runtime_error(
            "Model has " + std::to_string(num_classes) + " classes but " +
            std::to_string(num_labels) + " labels were given. Pass the matching classes file.");
    }

    const float* logits = output_tensors[0].GetTensorData<float>();
    return std::max_element(logits, logits + num_classes) - logits;
}

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <onnx_model_path> <image_path> [classes_file]\n";
        return 1;
    }

    std::string model_path = argv[1];
    std::string image_path = argv[2];

    try {
        std::vector<std::string> labels = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"};
        if (argc > 3) labels = load_labels(argv[3]);

        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "handwriting_ocr");
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(1);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

        Ort::Session session(env, model_path.c_str(), session_options);

        Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(
            OrtArenaAllocator,
            OrtMemTypeDefault
        );

        cv::Mat img = cv::imread(image_path, cv::IMREAD_GRAYSCALE);
        if (img.empty()) {
            std::cerr << "Failed to load image: " << image_path << "\n";
            return 1;
        }

        // Determine background polarity (bright vs dark)
        double mean_val = cv::mean(img)[0];
        bool bright_background = mean_val > 128.0;
        std::cout << "Mean intensity: " << mean_val
                  << " -> bright_background=" << (bright_background ? "true" : "false") << "\n";

        // Segment characters from binary image
        cv::Mat bin_seg;
        if (bright_background) {
            cv::threshold(img, bin_seg, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
        } else {
            cv::threshold(img, bin_seg, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
        }

        auto lines = extract_lines_from_binary(bin_seg);
        if (lines.empty()) {
            std::cerr << "No valid character boxes found.\n";
            return 1;
        }

        // Visualize detected boxes
        cv::Mat vis;
        cv::cvtColor(img, vis, cv::COLOR_GRAY2BGR);
        for (const auto& line : lines) {
            for (const auto& r : line) {
                cv::rectangle(vis, r, cv::Scalar(0, 0, 255), 1);
            }
        }
        cv::imwrite("debug_boxes.png", vis);

        // Recognize each character, fixing polarity for MNIST-style model
        std::string result;
        int index = 0;
        for (const auto& line : lines) {
            if (!result.empty()) result += "\n";
            for (const auto& r : line) {
                cv::Mat roi_gray = img(r).clone();
                if (bright_background) {
                    cv::bitwise_not(roi_gray, roi_gray);
                }

                auto input_tensor_values = preprocess_char(roi_gray);
                result += labels[infer_class(session, memory_info, input_tensor_values, labels.size())];

                cv::Mat debugMat(28, 28, CV_32F, input_tensor_values.data());
                cv::Mat debugU8;
                debugMat.convertTo(debugU8, CV_8U, 255.0);
                cv::imwrite("digit_" + std::to_string(index) + ".png", debugU8);
                ++index;
            }
        }

        std::cout << "Recognized sequence: " << result << "\n";
        std::cout << "Saved " << index << " digit crops as digit_0.png, digit_1.png, ...\n";
        std::cout << "Saved debug_boxes.png for visualization.\n";

    } catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime error: " << e.what() << "\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Std exception: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
