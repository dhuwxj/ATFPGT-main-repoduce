# extract_requirements.py

def extract_pip_requirements(input_file, output_file):
    """
    从conda导出的requirements.txt文件中提取包名和版本号，
    生成适用于pip install的格式化文件

    Args:
        input_file (str): 输入的requirements.txt文件路径
        output_file (str): 输出的pip格式requirements文件路径
    """
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # 跳过第一行（标题行）并过滤空行
    package_lines = [line.strip() for line in lines[1:] if line.strip()]

    pip_requirements = []
    for line in package_lines:
        # 分割每行的字段
        parts = line.split()
        if len(parts) >= 2:
            package_name = parts[0]
            version = parts[1]
            # 生成pip格式的包声明
            pip_requirements.append(f"{package_name}=={version}")

    # 写入输出文件
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(pip_requirements))

    print(f"已成功提取 {len(pip_requirements)} 个包到 {output_file}")


if __name__ == "__main__":
    # 指定输入和输出文件路径
    input_requirements = "requirements.txt"
    output_requirements = "requirements-pip.txt"

    # 执行提取操作
    extract_pip_requirements(input_requirements, output_requirements)
