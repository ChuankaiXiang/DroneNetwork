import argparse
import logging
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import time
from collections import defaultdict

from pathlib import Path

if __package__:
    from .New_drone_network_BE1_toy_shizhongjiashu import NetworkMonitor, load_monitor_json
else:
    from New_drone_network_BE1_toy_shizhongjiashu import NetworkMonitor, load_monitor_json

logger = logging.getLogger('DroneNetworkAnalysis')
DATA_DIR = Path(__file__).resolve().parent


def rebuild_monitor_from_json_data(data, network=None):
    """从JSON数据重建NetworkMonitor对象（兼容版本）"""
    monitor = NetworkMonitor(network)
    
    # 恢复基本数据
    monitor.timestamps = data.get('timestamps', [])
    monitor.link_loads = defaultdict(list, data.get('link_loads', {}))
    monitor.node_queues = defaultdict(list, data.get('node_queues', {}))
    monitor.endpoint_flow_queues = {
        source_region_id: {
            destination_region_id: list(queue_lengths)
            for destination_region_id, queue_lengths in destination_queues.items()
        }
        for source_region_id, destination_queues in
        data.get('endpoint_flow_queues', {}).items()
    }
    monitor.router_buffers = defaultdict(list, data.get('router_buffers', {}))
    
    # 恢复 per-link 队列数据
    monitor.edge_router_link_buffers = defaultdict(list, data.get('edge_router_link_buffers', {}))
    
    # 创建简化的packet对象
    class SimplePacket:
        def __init__(self, data):
            for key, value in data.items():
                setattr(self, key, value)
    
    # JSON格式使用'packets'
    packets_data = data.get('packets', [])
    monitor.all_packets = [SimplePacket(pkt_data) for pkt_data in packets_data]
    monitor.packet_ids = {pkt.packet_id for pkt in monitor.all_packets}
    
    # 添加失败预订数量
    if 'metadata' in data and 'failed_bookings' in data['metadata']:
        monitor.failed_booking_count = data['metadata']['failed_bookings']
    else:
        monitor.failed_booking_count = 0
    
    # 保存网络结构信息
    if 'network_structure' in data:
        monitor.network_structure = data['network_structure']
    
    # 新增：恢复生成数据
    if 'generation_data' in data:
        gen_data = data['generation_data']
        monitor.demand_pattern = gen_data.get('demand_pattern', 'unknown')
        monitor.peak_rate = gen_data.get('peak_rate')
        monitor.base_rate = gen_data.get('base_rate')
        monitor.generation_times = gen_data.get('generation_times', [])
        monitor.generation_rates = gen_data.get('generation_rates', [])
        monitor.generation_stats = gen_data.get('generation_stats')
        
        logger.info(f"恢复生成数据: 模式={monitor.demand_pattern}, "
                   f"时间点数={len(monitor.generation_times)}")
    
    logger.info(f"成功重建监控对象: {len(monitor.all_packets)} 架无人机, {len(monitor.timestamps)} 个时间点")
    return monitor
def plot_queue_time_over_simulation(monitor, save_plots=True, figsize=(10, 8)):
    """
    独立绘制队列时间随仿真时间变化的图表
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    # 1. 筛选已完成的区域间通信无人机
    arrived_packets = []
    for packet in monitor.all_packets:
        is_completed = getattr(packet, 'is_completed', False)
        is_inter_region = getattr(packet, 'is_inter_region', False)
        
        if is_completed and is_inter_region:
            arrived_packets.append(packet)
    
    if not arrived_packets:
        print("❌ 没有找到已完成的区域间通信无人机数据")
        return None
    
    print(f"✅ 找到 {len(arrived_packets)} 架已完成的区域间通信无人机")
    
    # 2. 找到仿真开始的绝对时间
    simulation_start_time = None
    
    # 方法1: 从所有packet的creation_time中找最早的时间
    creation_times = []
    for packet in monitor.all_packets:
        if hasattr(packet, 'creation_time') and packet.creation_time:
            creation_times.append(packet.creation_time)
    
    if creation_times:
        simulation_start_time = min(creation_times)
        print(f"🕒 仿真开始时间: {simulation_start_time}")
    
    # 方法2: 如果没有creation_time，从arrival_time推断
    if simulation_start_time is None:
        all_arrival_times = []
        for packet in monitor.all_packets:
            if hasattr(packet, 'arrival_time') and packet.arrival_time:
                all_arrival_times.append(packet.arrival_time)
        
        if all_arrival_times:
            simulation_start_time = min(all_arrival_times)
            print(f"🕒 从到达时间推断的仿真开始时间: {simulation_start_time}")
    
    if simulation_start_time is None:
        print("❌ 无法确定仿真开始时间")
        return None
    
    # 3. 计算相对时间并准备数据
    arrival_times = []
    queue_times = []
    
    for packet in arrived_packets:
        arrival_time = getattr(packet, 'arrival_time', None)
        queue_time = getattr(packet, 'total_queue_time', 0)
        
        if arrival_time is not None:
            # 计算相对仿真时间（秒）
            relative_simulation_time = arrival_time - simulation_start_time
            arrival_times.append(relative_simulation_time)
            queue_times.append(queue_time)
    
    if not arrival_times:
        print("❌ 没有有效的到达时间数据")
        return None
    
    print(f"📊 处理了 {len(arrival_times)} 个数据点")
    print(f"📊 仿真时间范围: 0 到 {max(arrival_times):.1f} 秒 ({max(arrival_times)/60:.1f} 分钟)")
    
    # 4. 创建图表
    fig, ax = plt.subplots(figsize=figsize)
    
    # 按时间排序
    sorted_data = sorted(zip(arrival_times, queue_times))
    arrival_times_sorted, queue_times_sorted = zip(*sorted_data)
    
    # 绘制散点图
    scatter = ax.scatter(arrival_times_sorted, queue_times_sorted, 
                        alpha=0.6, s=30, c='blue', edgecolors='navy', linewidth=0.5,label='Queue Time at Edge Router')
    
    # 添加移动平均线
    window_size = max(10, len(queue_times_sorted) // 20)
    if len(queue_times_sorted) >= window_size:
        moving_avg = np.convolve(queue_times_sorted, np.ones(window_size)/window_size, mode='valid')
        moving_avg_times = arrival_times_sorted[window_size-1:]
        ax.plot(moving_avg_times, moving_avg, 'r-', linewidth=2.5, 
               label=f'Average', alpha=0.8)
        ax.legend(fontsize=22)
    
    # 设置标题和标签
    ax.set_xlabel('Simulation (seconds)', fontsize=22, fontweight='bold')
    ax.set_ylabel('Queue time (seconds)', fontsize=22, fontweight='bold')
    # ax.set_title('Delay Time Evolution During Simulation\n(Completed Inter-Region Drones)', 
    #             fontsize=16, fontweight='bold', pad=20)
    ax.set_ylim(0,500)
    # 网格和样式
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.tick_params(axis='both', labelsize=22)
    
    # 设置背景色
    # ax.set_facecolor('#f8f9fa')
    
    # 添加统计信息文本框
    max_sim_time = max(arrival_times_sorted)
    avg_queue_time = np.mean(queue_times_sorted)
    median_queue_time = np.median(queue_times_sorted)
    
    # stats_text = (f'Simulation Duration: {max_sim_time:.0f}s ({max_sim_time/60:.1f}min)\n'
    #              f'Total Drones: {len(arrival_times)}\n'
    #              f'Avg Queue Time: {avg_queue_time:.3f}s\n'
    #              f'Median Queue Time: {median_queue_time:.3f}s')
    
    # ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=11,
    #        bbox=dict(boxstyle="round,pad=0.5", facecolor='lightblue', alpha=0.8),
    #        verticalalignment='top')
    
    # # 添加平均线
    # ax.axhline(y=avg_queue_time, color='green', linestyle='--', alpha=0.7, linewidth=1.5,
    #           label=f'Overall Average: {avg_queue_time:.3f}s')
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    if save_plots:
        filename = 'queue_time_over_simulation.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✅ 图表已保存为 {filename}")
    
    plt.show()
    
    # 返回统计数据
    return {
        'simulation_duration': max_sim_time,
        'total_drones': len(arrival_times),
        'avg_queue_time': avg_queue_time,
        'median_queue_time': median_queue_time,
        'min_queue_time': min(queue_times_sorted),
        'max_queue_time': max(queue_times_sorted),
        'data': list(zip(arrival_times_sorted, queue_times_sorted))
    }
def analyze_queue_times(monitor, save_plots=True):
    """
    分析已完成的区域间通信无人机的队列时间并进行多种可视化
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns
    from collections import defaultdict
    
    # 1. 筛选已完成的区域间通信无人机 - 修改筛选条件
    arrived_packets = []
    for packet in monitor.all_packets:
        # 同时满足两个条件：已完成 AND 区域间通信
        is_completed = getattr(packet, 'is_completed', False)
        is_inter_region = getattr(packet, 'is_inter_region', False)
        
        if is_completed and is_inter_region:
            arrived_packets.append(packet)
    
    if not arrived_packets:
        print("❌ 没有找到已完成的区域间通信无人机数据")
        # 打印调试信息
        total_packets = len(monitor.all_packets)
        completed_packets = sum(1 for p in monitor.all_packets if getattr(p, 'is_completed', False))
        inter_region_packets = sum(1 for p in monitor.all_packets if getattr(p, 'is_inter_region', False))
        
        print(f"📊 调试信息:")
        print(f"   总无人机数: {total_packets}")
        print(f"   已完成的无人机: {completed_packets}")
        print(f"   区域间通信无人机: {inter_region_packets}")
        return
    
    print(f"✅ 找到 {len(arrived_packets)} 架已完成的区域间通信无人机")
    
    # 2. 提取队列时间数据 - 由于都是区域间通信，不需要再区分
    queue_times = []
    
    for packet in arrived_packets:
        queue_time = getattr(packet, 'total_queue_time', 0)
        queue_times.append(queue_time)
    
    # 3. 创建多种可视化图表
    fig = plt.figure(figsize=(20, 16))
    
    # 3.1 总体分布直方图 + 统计信息
    ax1 = plt.subplot(3, 3, 1)
    plt.hist(queue_times, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    plt.axvline(np.mean(queue_times), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(queue_times):.2f}')
    plt.axvline(np.median(queue_times), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(queue_times):.2f}')
    plt.title('Queue Time Distribution\n(Completed Inter-Region Drones)', fontsize=14, fontweight='bold')
    plt.xlabel('Total Queue Time')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 3.2 箱线图 - 改为显示不同源区域的对比
    ax2 = plt.subplot(3, 3, 2)
    source_regions = {}
    for packet in arrived_packets:
        source_region = getattr(packet, 'source_region', 'Unknown')
        if source_region not in source_regions:
            source_regions[source_region] = []
        source_regions[source_region].append(getattr(packet, 'total_queue_time', 0))
    
    if len(source_regions) > 1:
        # 只显示前5个区域（数量最多的）
        sorted_regions = sorted(source_regions.items(), key=lambda x: len(x[1]), reverse=True)[:5]
        data_to_plot = [times for _, times in sorted_regions]
        labels = [f'{region}\n({len(times)})' for region, times in sorted_regions]
        
        plt.boxplot(data_to_plot, labels=labels)
        plt.title('Queue Time by Source Region', fontsize=14, fontweight='bold')
        plt.ylabel('Total Queue Time')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
    else:
        plt.text(0.5, 0.5, 'Only one source region\nfound', ha='center', va='center', transform=ax2.transAxes)
        plt.title('Queue Time by Source Region', fontsize=14, fontweight='bold')
    
    # 3.3 累积分布函数 (CDF)
    ax3 = plt.subplot(3, 3, 3)
    sorted_queue_times = np.sort(queue_times)
    y = np.arange(1, len(sorted_queue_times) + 1) / len(sorted_queue_times)
    plt.plot(sorted_queue_times, y, 'b-', linewidth=2)
    plt.axvline(np.percentile(queue_times, 50), color='green', linestyle='--', label='50th percentile')
    plt.axvline(np.percentile(queue_times, 90), color='orange', linestyle='--', label='90th percentile')
    plt.axvline(np.percentile(queue_times, 95), color='red', linestyle='--', label='95th percentile')
    plt.title('Queue Time CDF', fontsize=14, fontweight='bold')
    plt.xlabel('Total Queue Time')
    plt.ylabel('Cumulative Probability')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 3.4 按源区域分组的队列时间 - 柱状图
    ax4 = plt.subplot(3, 3, 4)
    if source_regions:
        regions = list(source_regions.keys())[:10]  # 只显示前10个区域
        avg_times = [np.mean(source_regions[region]) for region in regions]
        
        plt.bar(range(len(regions)), avg_times, color='lightcoral', alpha=0.7)
        plt.xticks(range(len(regions)), regions, rotation=45, ha='right')
        plt.title('Average Queue Time by Source Region', fontsize=14, fontweight='bold')
        plt.ylabel('Average Queue Time')
        plt.grid(True, alpha=0.3)
    
    # 3.5 队列时间 vs 飞行时间散点图
    ax5 = plt.subplot(3, 3, 5)
    flight_times = []
    queue_times_scatter = []
    for packet in arrived_packets:
        flight_time = getattr(packet, 'total_flight_time', 0)
        queue_time = getattr(packet, 'total_queue_time', 0)
        if flight_time > 0:  # 只包含有效飞行时间的数据
            flight_times.append(flight_time)
            queue_times_scatter.append(queue_time)
    
    if flight_times and queue_times_scatter:
        plt.scatter(flight_times, queue_times_scatter, alpha=0.6, s=30)
        plt.xlabel('Total Flight Time')
        plt.ylabel('Total Queue Time')
        plt.title('Queue Time vs Flight Time', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        # 添加相关系数
        corr_coeff = np.corrcoef(flight_times, queue_times_scatter)[0, 1]
        plt.text(0.05, 0.95, f'Correlation: {corr_coeff:.3f}', 
                transform=ax5.transAxes, fontsize=12,
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
    
    # 3.6 队列时间随到达时间的变化
    ax6 = plt.subplot(3, 3, 6)
    arrival_times = []
    queue_times_over_time = []

    # 找到仿真开始的绝对时间
    simulation_start_time = None

    # 方法1: 从所有packet的creation_time中找最早的时间作为仿真开始时间
    creation_times = []
    for packet in monitor.all_packets:
        if hasattr(packet, 'creation_time') and packet.creation_time:
            creation_times.append(packet.creation_time)

    if creation_times:
        simulation_start_time = min(creation_times)
        print(f"🕒 仿真开始时间: {simulation_start_time}")

    # 方法2: 如果没有creation_time，从arrival_time推断
    if simulation_start_time is None:
        all_arrival_times = []
        for packet in monitor.all_packets:
            if hasattr(packet, 'arrival_time') and packet.arrival_time:
                all_arrival_times.append(packet.arrival_time)
        
        if all_arrival_times:
            simulation_start_time = min(all_arrival_times)
            print(f"🕒 从到达时间推断的仿真开始时间: {simulation_start_time}")

    # 计算相对时间并准备数据
    if simulation_start_time is not None:
        for packet in arrived_packets:
            arrival_time = getattr(packet, 'arrival_time', None)
            queue_time = getattr(packet, 'total_queue_time', 0)
            
            if arrival_time is not None:
                # 计算相对仿真时间（秒）
                relative_simulation_time = arrival_time - simulation_start_time
                arrival_times.append(relative_simulation_time)
                queue_times_over_time.append(queue_time)
                
        print(f"📊 处理了 {len(arrival_times)} 个数据点")
        print(f"📊 仿真时间范围: 0 到 {max(arrival_times):.1f} 秒")

    if arrival_times and queue_times_over_time:
        # 按时间排序
        sorted_data = sorted(zip(arrival_times, queue_times_over_time))
        arrival_times_sorted, queue_times_sorted = zip(*sorted_data)
        
        plt.scatter(arrival_times_sorted, queue_times_sorted, alpha=0.6, s=20)
        
        # 添加移动平均线
        window_size = max(10, len(queue_times_sorted) // 20)
        if len(queue_times_sorted) >= window_size:
            moving_avg = np.convolve(queue_times_sorted, np.ones(window_size)/window_size, mode='valid')
            moving_avg_times = arrival_times_sorted[window_size-1:]
            plt.plot(moving_avg_times, moving_avg, 'r-', linewidth=2, label=f'Moving Avg (n={window_size})')
            plt.legend()
        
        plt.xlabel('Simulation Time (seconds)', fontsize=12)
        plt.ylabel('Queue Time', fontsize=12)
        plt.title('Queue Time Over Simulation Time', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        # # 添加仿真信息
        # max_sim_time = max(arrival_times_sorted)
        # plt.text(0.02, 0.98, f'Simulation Duration: {max_sim_time:.0f}s ({max_sim_time/60:.1f}min)', 
        #         transform=ax6.transAxes, fontsize=10,
        #         bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.8),
        #         verticalalignment='top')
    else:
        plt.text(0.5, 0.5, 'No arrival time data available\nfor simulation time conversion', 
                ha='center', va='center', transform=ax6.transAxes, fontsize=12)
        plt.xlabel('Simulation Time (seconds)', fontsize=12)
        plt.ylabel('Queue Time', fontsize=12)
        plt.title('Queue Time Over Simulation Time', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
    
    # 3.7 队列时间分位数表
    ax7 = plt.subplot(3, 3, 7)
    ax7.axis('off')
    
    percentiles = [10, 25, 50, 75, 90, 95, 99]
    percentile_values = [np.percentile(queue_times, p) for p in percentiles]
    
    stats_data = [
        ['Metric', 'Value'],
        ['Count', f'{len(queue_times)}'],
        ['Mean', f'{np.mean(queue_times):.3f}'],
        ['Std Dev', f'{np.std(queue_times):.3f}'],
        ['Min', f'{np.min(queue_times):.3f}'],
        ['Max', f'{np.max(queue_times):.3f}'],
        ['', ''],
        ['Percentiles', '']
    ]
    
    for p, v in zip(percentiles, percentile_values):
        stats_data.append([f'{p}th', f'{v:.3f}'])
    
    table = ax7.table(cellText=stats_data, loc='center', cellLoc='left')
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2)
    ax7.set_title('Queue Time Statistics', fontsize=14, fontweight='bold', pad=20)
    
    # 3.8 按跳数分组的队列时间
    ax8 = plt.subplot(3, 3, 8)
    hop_queue_times = defaultdict(list)
    for packet in arrived_packets:
        traveled_hops = getattr(packet, 'traveled_hops', 0)
        queue_time = getattr(packet, 'total_queue_time', 0)
        hop_queue_times[traveled_hops].append(queue_time)
    
    if hop_queue_times:
        hops = sorted(hop_queue_times.keys())
        avg_queue_by_hops = [np.mean(hop_queue_times[h]) for h in hops]
        
        plt.bar(hops, avg_queue_by_hops, color='lightgreen', alpha=0.7)
        plt.xlabel('Number of Hops')
        plt.ylabel('Average Queue Time')
        plt.title('Queue Time vs Number of Hops', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
    
    # 3.9 队列时间热力图（源-目标区域对）
    ax9 = plt.subplot(3, 3, 9)
    
    # 创建源-目标区域的队列时间矩阵
    region_pairs = defaultdict(list)
    for packet in arrived_packets:
        source_region = getattr(packet, 'source_region', 'Unknown')
        dest_region = getattr(packet, 'destination_region', 'Unknown')
        queue_time = getattr(packet, 'total_queue_time', 0)
        region_pairs[(source_region, dest_region)].append(queue_time)
    
    if region_pairs:
        # 获取所有区域
        all_regions = set()
        for (src, dst) in region_pairs.keys():
            all_regions.add(src)
            all_regions.add(dst)
        
        all_regions = sorted(list(all_regions))[:8]  # 限制显示前8个区域
        
        if len(all_regions) > 1:
            # 创建矩阵
            matrix = np.zeros((len(all_regions), len(all_regions)))
            for i, src in enumerate(all_regions):
                for j, dst in enumerate(all_regions):
                    if (src, dst) in region_pairs:
                        matrix[i][j] = np.mean(region_pairs[(src, dst)])
            
            # 绘制热力图
            im = ax9.imshow(matrix, cmap='YlOrRd', aspect='auto')
            ax9.set_xticks(range(len(all_regions)))
            ax9.set_yticks(range(len(all_regions)))
            ax9.set_xticklabels(all_regions, rotation=45, ha='right')
            ax9.set_yticklabels(all_regions)
            ax9.set_title('Avg Queue Time Heatmap\n(Source → Destination)', fontsize=14, fontweight='bold')
            
            # 添加颜色条
            plt.colorbar(im, ax=ax9, fraction=0.046, pad=0.04)
            
            # 添加数值标注
            for i in range(len(all_regions)):
                for j in range(len(all_regions)):
                    if matrix[i][j] > 0:
                        ax9.text(j, i, f'{matrix[i][j]:.2f}', 
                               ha='center', va='center', fontsize=8)
    
    plt.suptitle(f'Queue Time Analysis - {len(arrived_packets)} Completed Inter-Region Drones', 
                fontsize=18, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    if save_plots:
        plt.savefig('inter_region_queue_time_analysis.png', dpi=300, bbox_inches='tight')
        print("✅ 图表已保存为 inter_region_queue_time_analysis.png")
    
    plt.show()
    
    # 4. 打印详细统计信息
    print("\n" + "="*60)
    print("📊 区域间通信队列时间分析报告")
    print("="*60)
    print(f"已完成的区域间通信无人机数量: {len(arrived_packets)}")
    print(f"\n队列时间统计:")
    print(f"  平均值: {np.mean(queue_times):.3f}")
    print(f"  中位数: {np.median(queue_times):.3f}")
    print(f"  标准差: {np.std(queue_times):.3f}")
    print(f"  最小值: {np.min(queue_times):.3f}")
    print(f"  最大值: {np.max(queue_times):.3f}")
    
    # 按源区域统计
    if source_regions:
        print(f"\n按源区域统计:")
        for region, times in sorted(source_regions.items(), key=lambda x: np.mean(x[1]), reverse=True):
            print(f"  {region}: {len(times)}架, 平均队列时间 {np.mean(times):.3f}")
        
    return {
        'queue_times': queue_times,
        'statistics': {
            'mean': np.mean(queue_times),
            'median': np.median(queue_times),
            'std': np.std(queue_times),
            'min': np.min(queue_times),
            'max': np.max(queue_times)
        },
        'source_regions': source_regions
    }
def plot_generation_rate_from_monitor(monitor, save_plots=True):
    """从monitor重建并绘制无人机生成率曲线"""
    import matplotlib.pyplot as plt
    import numpy as np
    
    # 检查是否有生成数据
    if not hasattr(monitor, 'generation_times') or not monitor.generation_times:
        print("❌ 没有找到生成率数据")
        return None
    
    if not hasattr(monitor, 'generation_rates') or not monitor.generation_rates:
        print("❌ 没有找到生成率数据")
        return None
    
    demand_pattern = getattr(monitor, 'demand_pattern', 'unknown')
    
    print(f"✅ 找到生成数据: {len(monitor.generation_times)} 个时间点")
    print(f"📊 需求模式: {demand_pattern}")
    
    plt.rcParams.update({'font.size': 16})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # 上图：生成率曲线
    ax1.plot(monitor.generation_times, monitor.generation_rates, 'b-', linewidth=2)
    ax1.fill_between(monitor.generation_times, 0, monitor.generation_rates, alpha=0.3)
    ax1.set_title(f'Drone Generation Rate Over Time ({demand_pattern} pattern)', 
                  fontsize=18, fontweight='bold')
    ax1.set_xlabel('Time (seconds)', fontsize=16)
    ax1.set_ylabel('Generation Probability', fontsize=16)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1)
    
    # 下图：实际生成的无人机数量
    if hasattr(monitor, 'generation_stats') and monitor.generation_stats:
        stats = monitor.generation_stats
        bin_centers = stats['bin_centers']
        actual_counts = stats['actual_counts']
        window_size = stats['window_size']
        
        ax2.bar(bin_centers, actual_counts, width=window_size*0.8, 
                alpha=0.7, color='green', edgecolor='black')
        ax2.set_title(f'Actual Drone Generation (per {window_size}s window)', 
                      fontsize=18, fontweight='bold')
        ax2.set_xlabel('Time (seconds)', fontsize=16)
        ax2.set_ylabel('Number of Drones', fontsize=16)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # 添加统计信息
        total_drones = stats['total_drones']
        avg_per_window = stats['avg_per_window']
        max_per_window = stats['max_per_window']
        
        stats_text = f'Total: {total_drones}\nAvg per window: {avg_per_window:.1f}\nMax per window: {max_per_window}'
        ax2.text(0.98, 0.98, stats_text, transform=ax2.transAxes,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle="round,pad=0.5", facecolor='lightyellow', alpha=0.8),
                fontsize=14)
        
        print(f"📊 窗口统计:")
        print(f"   窗口大小: {window_size}秒")
        print(f"   总无人机: {total_drones}")
        print(f"   平均每窗口: {avg_per_window:.1f}")
        print(f"   最大每窗口: {max_per_window}")
    else:
        # 如果没有保存的统计数据，重新计算
        print("⚠️  没有找到预计算的统计数据，正在重新计算...")
        
        window_size = 30
        time_bins = np.arange(0, max(monitor.generation_times) + window_size, window_size)
        actual_counts = []
        
        # 获取仿真开始时间
        if len(monitor.all_packets) > 0:
            creation_times = [p.creation_time for p in monitor.all_packets if hasattr(p, 'creation_time')]
            if creation_times:
                first_packet_time = min(creation_times)
                simulation_start_time = first_packet_time - monitor.timestamps[0]
            else:
                simulation_start_time = 0
        else:
            simulation_start_time = 0
        
        for i in range(len(time_bins) - 1):
            count = 0
            for packet in monitor.all_packets:
                if hasattr(packet, 'creation_time'):
                    relative_time = packet.creation_time - simulation_start_time
                    if time_bins[i] <= relative_time < time_bins[i+1]:
                        count += 1
            actual_counts.append(count)
        
        bin_centers = [(time_bins[i] + time_bins[i+1])/2 for i in range(len(time_bins)-1)]
        
        ax2.bar(bin_centers, actual_counts, width=window_size*0.8, 
                alpha=0.7, color='green', edgecolor='black')
        ax2.set_title(f'Actual Drone Generation (per {window_size}s window)', 
                      fontsize=18, fontweight='bold')
        ax2.set_xlabel('Time (seconds)', fontsize=16)
        ax2.set_ylabel('Number of Drones', fontsize=16)
        ax2.grid(True, alpha=0.3, axis='y')
        
        total_drones = len(monitor.all_packets)
        avg_per_window = np.mean(actual_counts) if actual_counts else 0
        max_per_window = max(actual_counts) if actual_counts else 0
        
        stats_text = f'Total: {total_drones}\nAvg per window: {avg_per_window:.1f}\nMax per window: {max_per_window}'
        ax2.text(0.98, 0.98, stats_text, transform=ax2.transAxes,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle="round,pad=0.5", facecolor='lightyellow', alpha=0.8),
                fontsize=14)
    
    plt.tight_layout()
    
    if save_plots:
        filename = f'generation_rate_{demand_pattern}_rebuilt.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✅ 图表已保存为 {filename}")
    
    plt.show()
    
    return True

def plot_journey_time_distribution(monitor, save_path=None):
    """
    绘制跨区域传输无人机总旅程时间的分布直方图
    """
    # 1. 提取数据
    # 过滤掉没有完成旅程的包 (total_journey_time 为 None 或 0 的情况)
    # 仅选择 is_inter_region 为 True 的无人机
    journey_times = [
        pkt.total_journey_time 
        for pkt in monitor.all_packets 
        if hasattr(pkt, 'total_journey_time') and pkt.total_journey_time is not None and pkt.total_journey_time > 0
        and hasattr(pkt, 'is_inter_region') and pkt.is_inter_region
    ]
    
    if not journey_times:
        print("警告: 没有找到有效的跨区域旅程时间数据")
        return

    # 2. 设置绘图风格
    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    
    # 3. 绘制直方图和核密度估计(KDE)
    sns.histplot(journey_times, kde=True, bins=30, color='skyblue', edgecolor='black')
    
    # # 4. 添加统计线
    # mean_time = np.mean(journey_times)
    # median_time = np.median(journey_times)
    # plt.axvline(mean_time, color='red', linestyle='--', label=f'Mean: {mean_time:.2f} min')
    # plt.axvline(median_time, color='green', linestyle='-', label=f'Median: {median_time:.2f} min')
    
    # 5. 设置标签和标题
    plt.title('Distribution of Inter-Region Drone Total Journey Times', fontsize=14)
    plt.xlabel('Journey Time (minutes)', fontsize=12)
    plt.ylabel('Count (Number of Drones)', fontsize=12)
    plt.legend()
    
    # 6. 显示或保存
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"图表已保存至: {save_path}")
    else:
        plt.show()
    plt.close()

# ...existing code...
def compare_journey_time_distributions(be_monitor, tb_ot_monitor, save_path=None):
    """
    比较 BE 和 TB_OT 策略的旅程时间稳定性：CDF + 分位数 + 尾部概率
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    import numpy as np

    def _extract(m):
        return [
            pkt.total_journey_time for pkt in m.all_packets
            if getattr(pkt, 'total_journey_time', None) not in (None, 0)
            and getattr(pkt, 'is_inter_region', False)
        ]

    be = _extract(be_monitor)
    tb = _extract(tb_ot_monitor)
    if not be or not tb:
        print("警告: 无有效旅程时间数据"); return

    # 计算分位与尾部
    def stats(x):
        return {
            'p50': np.percentile(x, 50),
            'p90': np.percentile(x, 90),
            'p95': np.percentile(x, 95),
            'std': np.std(x),
            'mean': np.mean(x)
        }

    be_s = stats(be)
    tb_s = stats(tb)
    # 以全体的95分位设阈值或自定义阈值
    tail_th = np.percentile(be + tb, 95)
    be_tail = np.mean(np.array(be) > tail_th)
    tb_tail = np.mean(np.array(tb) > tail_th)

    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")

    # CDF
    sns.ecdfplot(be, label=f"BE (std={be_s['std']:.1f})", color='blue')
    sns.ecdfplot(tb, label=f"TB_OT (std={tb_s['std']:.1f})", color='orange')

    # 标注分位线
    for stats_dict, color, name in [(be_s, 'blue', 'BE'), (tb_s, 'orange', 'TB')]:
        plt.axvline(stats_dict['p90'], color=color, ls='--', alpha=0.6)
        plt.text(stats_dict['p90'], 0.05, f"{name} P90={stats_dict['p90']:.0f}", rotation=90, color=color, va='bottom')
        plt.axvline(stats_dict['p95'], color=color, ls='-.', alpha=0.6)
        plt.text(stats_dict['p95'], 0.15, f"{name} P95={stats_dict['p95']:.0f}", rotation=90, color=color, va='bottom')

    # 尾部阈值线
    plt.axvline(tail_th, color='red', ls=':', alpha=0.7, label=f"Tail threshold (95% overall)={tail_th:.0f}")
    plt.text(tail_th, 0.35, f"P(T>thr): BE={be_tail:.3f}, TB={tb_tail:.3f}", rotation=90, color='red', va='bottom')

    plt.xlabel('Journey Time (seconds)')
    plt.ylabel('CDF')
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    else:
        plt.show()

# ...existing code...
def plot_journey_delay_deviation(monitor, save_path=None, figsize=(10, 8)):
    """
    绘制实际旅程时间与理想飞行时间的偏差图
    
    偏差 = total_journey_time - total_flight_time
    表示由于拥堵、排队导致的额外延迟
    
    现在拆分为两个独立的图文件
    """
    import matplotlib.pyplot as plt
    import numpy as np

    # ---------- 1. 提取数据 ----------
    data_points = []
    
    # 找仿真开始时间
    creation_times = [
        p.creation_time for p in monitor.all_packets
        if hasattr(p, 'creation_time') and p.creation_time
    ]
    simulation_start = min(creation_times) if creation_times else 0

    for pkt in monitor.all_packets:
        journey_time = getattr(pkt, 'total_journey_time', None)
        flight_time = getattr(pkt, 'total_flight_time', None)
        arrival_time = getattr(pkt, 'arrival_time', None)
        is_inter_region = getattr(pkt, 'is_inter_region', False)
        is_completed = getattr(pkt, 'is_completed', False)

        # 只统计有效且完成的跨区域无人机
        if (journey_time and journey_time > 0 and 
            flight_time and flight_time > 0 and 
            arrival_time and is_inter_region and is_completed):
            
            relative_time = arrival_time - simulation_start
            deviation = journey_time - flight_time  # 偏差 = 实际 - 理想
            data_points.append((relative_time, deviation, flight_time, journey_time))

    if not data_points:
        print("警告: 没有有效的偏差数据")
        return

    # 排序
    data_points.sort(key=lambda x: x[0])
    times = np.array([d[0] for d in data_points])
    deviations = np.array([d[1] for d in data_points])
    flight_times = np.array([d[2] for d in data_points])
    journey_times = np.array([d[3] for d in data_points])

    print(f"📊 共 {len(data_points)} 个数据点")
    print(f"📊 平均理想飞行时间: {flight_times.mean():.1f}s")
    print(f"📊 平均实际旅程时间: {journey_times.mean():.1f}s")
    print(f"📊 平均偏差(延迟): {deviations.mean():.1f}s")
    print(f"📊 偏差标准差: {deviations.std():.1f}s")

    # ---------- 2. 图1：偏差散点图 ----------
    fig1, ax1 = plt.subplots(figsize=figsize)
    
    ax1.scatter(times, deviations, alpha=0.5, s=20, c='blue', 
                label='Deviation of request completion time')
    
    # 添加移动平均线
    window_size = max(10, len(deviations) // 20)
    if len(deviations) >= window_size:
        moving_avg = np.convolve(deviations, np.ones(window_size)/window_size, mode='valid')
        moving_avg_times = times[window_size-1:]
        ax1.plot(moving_avg_times, moving_avg, 'r-', linewidth=2.5,
                label='Average', alpha=0.8)
    
    ax1.set_xlabel('Simulation Time (seconds)', fontsize=22, fontweight='bold')
    ax1.set_ylabel('Deviation (seconds)', fontsize=22, fontweight='bold')
    ax1.legend(fontsize=22, loc='upper left')
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='both', labelsize=20)
    ax1.set_ylim(-50, 500)

    plt.tight_layout()

    if save_path:
        # 生成第一个图的文件名
        base_name = save_path.rsplit('.', 1)[0] if '.' in save_path else save_path
        ext = save_path.rsplit('.', 1)[1] if '.' in save_path else 'png'
        deviation_save_path = f"{base_name}_deviation.{ext}"
        plt.savefig(deviation_save_path, dpi=300, bbox_inches='tight')
        print(f"✅ 偏差图已保存至: {deviation_save_path}")

    plt.show()
    plt.close(fig1)

    # ---------- 3. 图2：理想飞行时间 vs 实际旅程时间 ----------
    fig2, ax2 = plt.subplots(figsize=figsize)
    
    ax2.scatter(times, flight_times, alpha=0.4, s=15, c='orange', 
                label='Ideal request completion time')
    ax2.scatter(times, journey_times, alpha=0.6, s=15, c='blue', 
                label='Actual request completion time')
    
    # 添加移动平均线
    window_size = max(10, len(journey_times) // 20)
    if len(journey_times) >= window_size:
        # 实际旅程时间的移动平均
        moving_avg_journey = np.convolve(journey_times, np.ones(window_size)/window_size, mode='valid')
        # 理想飞行时间的移动平均
        moving_avg_flight = np.convolve(flight_times, np.ones(window_size)/window_size, mode='valid')
        moving_avg_times = times[window_size-1:]
        ax2.plot(moving_avg_times, moving_avg_journey, 'r-', linewidth=2.5,
                label='Actual average', alpha=0.8)
        ax2.plot(moving_avg_times, moving_avg_flight, color='darkorange', linestyle='-', linewidth=2.5,
                label='Ideal average', alpha=0.8)
    
    ax2.set_xlabel('Simulation Time (seconds)', fontsize=22, fontweight='bold')
    ax2.set_ylabel('Request Completion Time (seconds)', fontsize=22, fontweight='bold')
    ax2.legend(fontsize=22, loc='upper left')
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(axis='both', labelsize=20)
    ax2.set_ylim(0, max(journey_times.max() * 1.05, 1800))

    plt.tight_layout()

    if save_path:
        # 生成第二个图的文件名
        comparison_save_path = f"{base_name}_comparison.{ext}"
        plt.savefig(comparison_save_path, dpi=300, bbox_inches='tight')
        print(f"✅ 对比图已保存至: {comparison_save_path}")

    plt.show()
    plt.close(fig2)

    return {
        'times': times,
        'deviations': deviations,
        'flight_times': flight_times,
        'journey_times': journey_times,
        'std_deviation': deviations.std()
    }



def plot_journey_time_scatter(monitor, save_path=None, figsize=(12, 8), n_clusters=4):
    """
    绘制 end-to-end travel time 散点图：
    X 轴为到达时间（仿真时间相对值），Y 轴为总 end-to-end travel time。
    纵轴做 1D 聚类，画出若干条水平均值线，用来刻画“典型飞行时间层级”（大致对应不同飞行距离），
    点在这些均值线上方的部分可理解为由拥堵/排队导致的额外 delay。
    """
    import matplotlib.pyplot as plt
    import numpy as np

    # ---------- 1. 提取数据 ----------
    data_points = []

    # 找仿真开始时间
    creation_times = [
        p.creation_time for p in monitor.all_packets
        if hasattr(p, 'creation_time') and p.creation_time
    ]
    simulation_start = min(creation_times) if creation_times else 0

    for pkt in monitor.all_packets:
        travel_time = getattr(pkt, 'total_journey_time', None)   # 变量名就不改了，免得你到处同步
        arrival_time = getattr(pkt, 'arrival_time', None)
        is_inter_region = getattr(pkt, 'is_inter_region', False)
        is_completed = getattr(pkt, 'is_completed', False)

        if travel_time and travel_time > 0 and arrival_time and is_inter_region and is_completed:
            relative_time = arrival_time - simulation_start
            data_points.append((relative_time, travel_time))

    if not data_points:
        print("警告: 没有有效的 end-to-end travel time 数据")
        return

    # 排序（按到达时间）
    data_points.sort(key=lambda x: x[0])
    times, journeys = zip(*data_points)
    times = np.array(times)
    journeys = np.array(journeys)

    print(f"📊 共 {len(data_points)} 个数据点")
    print(f"📊 End-to-end travel time 范围: {journeys.min():.1f} ~ {journeys.max():.1f} 秒")
    print(f"📊 平均: {journeys.mean():.1f}, 标准差: {journeys.std():.1f}")

    # ---------- 2. 纵轴 1D 聚类：得到若干条水平均值线 ----------
    def cluster_journey_levels(values, k=4, max_iter=50):
        """
        对一维的 values 做简单 k-means 聚类，返回按从小到大排序后的簇均值。
        这里完全用 numpy 手写，不依赖 sklearn。
        """
        data = values.reshape(-1, 1).astype(float)

        # 用分位数初始化中心，避免随机初始化太飘
        qs = np.linspace(0, 1, k + 2)[1:-1]
        centers = np.quantile(data, qs).flatten()

        for _ in range(max_iter):
            # 计算每个点到各中心的平方距离，并赋予最近的中心
            d2 = (data - centers.reshape(1, -1)) ** 2
            labels = np.argmin(d2, axis=1)

            new_centers = []
            for idx in range(k):
                mask = (labels == idx)
                if np.any(mask):
                    new_centers.append(data[mask].mean())
                else:
                    # 如果该簇没有点，就保留原中心
                    new_centers.append(centers[idx])

            new_centers = np.array(new_centers)
            if np.allclose(new_centers, centers):
                break
            centers = new_centers

        # 从小到大排序，便于解释：下面的簇≈短距离 / 基线，上面的≈长距离 / 高耗时
        centers = np.sort(centers)
        return centers

    cluster_levels = cluster_journey_levels(journeys, k=n_clusters)
    print("📊 聚类得到的典型时间层级(秒):", ", ".join(f"{lv:.1f}" for lv in cluster_levels))

    # ---------- 3. 绘图 ----------
    fig, ax = plt.subplots(figsize=figsize)

    # 散点图
    ax.scatter(times, journeys, alpha=0.5, s=20, c='blue',
               label='Request Completion Time')

    # # （删除原来的 moving average）
    # # --- 用若干条水平均值线替代 moving average ---
    # xmax = times.max()
    # for i, level in enumerate(cluster_levels):
    #     # 第一条线单独用一个 label 放进图例，后面的线只画不进 legend
    #     label = 'Cluster Mean Levels' if i == 0 else None
    #     ax.axhline(y=level,
    #                linestyle='--',
    #                linewidth=1.5,
    #                color='red',
    #                alpha=0.7,
    #                label=label)

    #     # 也可以在右边标注每条线的数值，方便阅读
    #     ax.text(xmax * 1.01, level,
    #             f'{level:.0f}s',
    #             va='bottom',
    #             fontsize=16,
    #             color='red')

    # y 轴范围可以视数据调一下
    ax.set_ylim(0, max(1800, journeys.max() * 1.05))

    # 这里统一把术语换掉：用 End-to-End Travel Time
    ax.set_xlabel('Simulation (seconds)', fontsize=22,fontweight='bold')
    ax.set_ylabel('Request Completion Time (seconds)', fontsize=22,fontweight='bold')

    ax.legend(fontsize=22)
    ax.grid(True, alpha=0.3)

    # # 为了让右侧文字不被裁掉，稍微扩一点 x 轴范围
    # ax.set_xlim(times.min(), xmax * 1.08)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ 图表已保存至: {save_path}")

    plt.show()

    return {
        'times': times,
        'journeys': journeys,
        'cluster_levels': cluster_levels,
    }




def compare_journey_time_scatter(be_monitor, tb_monitor, save_path=None, figsize=(14, 6)):
    """
    并排对比 BE 和 TB 的 journey time 散点图
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    def extract_data(monitor):
        data = []
        creation_times = [
            p.creation_time for p in monitor.all_packets 
            if hasattr(p, 'creation_time') and p.creation_time
        ]
        sim_start = min(creation_times) if creation_times else 0
        
        for pkt in monitor.all_packets:
            jt = getattr(pkt, 'total_journey_time', None)
            at = getattr(pkt, 'arrival_time', None)
            inter = getattr(pkt, 'is_inter_region', False)
            done = getattr(pkt, 'is_completed', False)
            
            if jt and jt > 0 and at and inter and done:
                data.append((at - sim_start, jt))
        
        data.sort()
        return data
    
    be_data = extract_data(be_monitor)
    tb_data = extract_data(tb_monitor)
    
    if not be_data or not tb_data:
        print("警告: 数据不足")
        return
    
    be_times, be_journeys = zip(*be_data)
    tb_times, tb_journeys = zip(*tb_data)
    
    # 统计
    print(f"BE: n={len(be_data)}, mean={np.mean(be_journeys):.1f}, std={np.std(be_journeys):.1f}")
    print(f"TB: n={len(tb_data)}, mean={np.mean(tb_journeys):.1f}, std={np.std(tb_journeys):.1f}")
    
    # 绘图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, sharey=True)
    
    # BE
    ax1.scatter(be_times, be_journeys, alpha=0.4, s=15, c='blue')
    ax1.axhline(np.mean(be_journeys), color='red', ls='--', label=f'Mean={np.mean(be_journeys):.0f}')
    ax1.set_xlabel('Arrival Time (s)', fontsize=12)
    ax1.set_ylabel('Simulation (s)', fontsize=12)
    ax1.set_title(f'BE Strategy (std={np.std(be_journeys):.1f})', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # TB
    ax2.scatter(tb_times, tb_journeys, alpha=0.4, s=15, c='orange')
    ax2.axhline(np.mean(tb_journeys), color='red', ls='--', label=f'Mean={np.mean(tb_journeys):.0f}')
    ax2.set_xlabel('Simulation (s)', fontsize=12)
    ax2.set_title(f'TB Strategy (std={np.std(tb_journeys):.1f})', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # plt.suptitle('Journey Time Comparison: BE vs TB', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ 保存至: {save_path}")
    
    plt.show()



def plot_backbone_link_loads(
    monitor,
    save_path='backbone_link_loads_by_direction.png',
    figsize=(10, 8),
    label_fontsize=16
):
    """绘制每条有向骨干链路的负载随仿真时间变化。"""
    network_structure = getattr(monitor, 'network_structure', {})
    links = network_structure.get('links', []) if isinstance(network_structure, dict) else []
    backbone_link_ids = [
        link['link_id']
        for link in links
        if link.get('link_type') == 'backbone' and 'link_id' in link
    ]

    missing_loads = [link_id for link_id in backbone_link_ids if link_id not in monitor.link_loads]
    if missing_loads:
        raise ValueError(f"缺少骨干链路负载数据: {', '.join(missing_loads)}")
    if not backbone_link_ids:
        raise ValueError("JSON中没有找到骨干链路信息")

    fig, ax = plt.subplots(figsize=figsize)
    for link_id in sorted(backbone_link_ids):
        loads = monitor.link_loads[link_id]
        sample_count = min(len(monitor.timestamps), len(loads))
        if sample_count == 0:
            continue

        label = link_id.removeprefix('e_').replace('_', ' → ')
        ax.plot(
            monitor.timestamps[:sample_count],
            np.asarray(loads[:sample_count], dtype=float) * 100,
            label=label,
            linewidth=1.5
        )

    if not ax.lines:
        plt.close(fig)
        raise ValueError("骨干链路没有可绘制的负载采样数据")

    ax.set_xlabel('Simulation Time (seconds)', fontsize=label_fontsize)
    ax.set_ylabel('Backbone Link Load (%)', fontsize=label_fontsize)
    ax.grid(True, alpha=0.3)
    ax.legend(
        loc='upper center',
        bbox_to_anchor=(0.5, -0.15),
        ncol=min(5, len(ax.lines)),
        fontsize=16,
        frameon=False
    )
    fig.subplots_adjust(bottom=0.30, top=0.93)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_endpoint_queue_lengths_by_region(
    monitor,
    save_path='endpoint_queue_lengths_by_region.png',
    figsize=(12, 8),
    label_fontsize=16
):
    """绘制各区域所有终端节点队列长度之和随仿真时间的变化。"""
    from matplotlib.ticker import MaxNLocator

    timestamps = monitor.timestamps
    node_queues = monitor.node_queues
    if not timestamps:
        raise ValueError("没有仿真时间戳数据")
    if not node_queues:
        raise ValueError("没有终端节点队列数据")

    network_structure = getattr(monitor, 'network_structure', {})
    region_end_nodes = {}

    if isinstance(network_structure, dict):
        regions = network_structure.get('regions', {})
        if isinstance(regions, dict):
            for region_id, region_info in regions.items():
                if isinstance(region_info, dict):
                    end_node_ids = region_info.get('end_node_ids', [])
                    if end_node_ids:
                        region_end_nodes[region_id] = sorted(set(end_node_ids))

        if not region_end_nodes:
            nodes = network_structure.get('nodes', {})
            if isinstance(nodes, dict):
                for node_id, node_info in nodes.items():
                    if isinstance(node_info, dict) and node_info.get('type') == 'EndNode':
                        region_id = node_info.get('region_id')
                        if region_id is not None:
                            region_end_nodes.setdefault(region_id, []).append(node_id)

    if not region_end_nodes:
        network = getattr(monitor, 'network', None)
        regions = getattr(network, 'regions', {})
        for region_id, region in regions.items():
            end_node_ids = [
                node.node_id for node in getattr(region, 'end_nodes', [])
            ]
            if end_node_ids:
                region_end_nodes[region_id] = sorted(set(end_node_ids))

    if not region_end_nodes:
        raise ValueError("无法从网络结构中确定终端节点所属区域")

    all_end_node_ids = {
        node_id for node_ids in region_end_nodes.values() for node_id in node_ids
    }
    missing_queue_ids = sorted(all_end_node_ids - set(node_queues))
    if missing_queue_ids:
        raise ValueError(
            "缺少以下终端节点的队列数据: " + ', '.join(missing_queue_ids)
        )

    mismatched_nodes = [
        node_id
        for node_id in sorted(all_end_node_ids)
        if len(node_queues[node_id]) != len(timestamps)
    ]
    if mismatched_nodes:
        raise ValueError(
            "终端节点队列数据长度与时间戳数量不一致: "
            + ', '.join(mismatched_nodes)
        )

    region_queue_totals = {
        region_id: np.sum(
            [np.asarray(node_queues[node_id], dtype=int) for node_id in node_ids],
            axis=0
        )
        for region_id, node_ids in sorted(region_end_nodes.items())
        if node_ids
    }
    if not region_queue_totals:
        raise ValueError("网络结构中没有可绘制的区域终端节点")

    fig, ax = plt.subplots(figsize=figsize)
    for region_id, queue_totals in region_queue_totals.items():
        ax.plot(timestamps, queue_totals, linewidth=1.8, label=str(region_id))

    ax.set_xlabel('Simulation Time (seconds)', fontsize=label_fontsize)
    ax.set_ylabel('Queued Drones at End Nodes', fontsize=label_fontsize)
    ax.set_title('End-Node Queue Length by Region')
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, alpha=0.3)
    ax.legend(
        loc='upper center',
        bbox_to_anchor=(0.5, -0.15),
        ncol=min(5, len(region_queue_totals)),
        fontsize=label_fontsize,
        frameon=False
    )
    fig.subplots_adjust(bottom=0.25, top=0.93)
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    return {
        region_id: queue_totals.tolist()
        for region_id, queue_totals in region_queue_totals.items()
    }


def plot_endpoint_flow_queues_by_region(
    monitor,
    save_path='endpoint_flow_queues_by_region.png',
    figsize=(10, 8),
    label_fontsize=16
):
    """在同一张图中绘制所有有向 OD 流量的 End Node 队列数量。"""
    from matplotlib.ticker import MaxNLocator

    flow_queues = getattr(monitor, 'endpoint_flow_queues', {})

    timestamps = monitor.timestamps
    if not timestamps:
        raise ValueError("没有仿真时间戳数据")

    plot_data = {}
    for source_region_id, destination_queues in sorted(flow_queues.items()):
        region_flows = {}
        for destination_region_id, queue_lengths in sorted(destination_queues.items()):
            if len(queue_lengths) != len(timestamps):
                raise ValueError(
                    f"{source_region_id}->{destination_region_id}队列数据长度"
                    "与时间戳数量不一致"
                )
            region_flows[destination_region_id] = queue_lengths
        if region_flows:
            plot_data[source_region_id] = region_flows

    observed_od_pairs = set()
    for packet in getattr(monitor, 'all_packets', []):
        source_region_id = getattr(packet, 'source_region_id', None)
        destination_region_id = getattr(packet, 'destination_region_id', None)
        if source_region_id is None:
            source_region = getattr(packet, 'source_region', None)
            source_region_id = getattr(source_region, 'region_id', None)
        if destination_region_id is None:
            destination_region = getattr(packet, 'destination_region', None)
            destination_region_id = getattr(destination_region, 'region_id', None)
        if source_region_id is not None and destination_region_id is not None:
            observed_od_pairs.add((source_region_id, destination_region_id))

    if not observed_od_pairs and not plot_data:
        network_structure = getattr(monitor, 'network_structure', {})
        regions = (
            network_structure.get('regions', {})
            if isinstance(network_structure, dict)
            else {}
        )
        if isinstance(regions, dict):
            region_ids = sorted(regions)
        else:
            network = getattr(monitor, 'network', None)
            region_ids = sorted(getattr(network, 'regions', {}))
        observed_od_pairs.update(
            (source_region_id, destination_region_id)
            for source_region_id in region_ids
            for destination_region_id in region_ids
            if source_region_id != destination_region_id
        )

    for source_region_id, destination_region_id in sorted(observed_od_pairs):
        plot_data.setdefault(source_region_id, {}).setdefault(
            destination_region_id,
            [0] * len(timestamps)
        )

    fig, ax = plt.subplots(figsize=figsize)
    for source_region_id, destination_queues in plot_data.items():
        for destination_region_id, queue_lengths in destination_queues.items():
            ax.plot(
                timestamps,
                queue_lengths,
                linewidth=1.6,
                label=f'OD: {source_region_id} → {destination_region_id}'
            )

    if not plot_data:
        ax.plot(timestamps, [0] * len(timestamps), linewidth=1.6, label='End Node Queue')

    ax.set_xlabel('Simulation Time (seconds)', fontsize=label_fontsize)
    ax.set_ylabel('Queued Drones at End Nodes', fontsize=label_fontsize)
    # ax.set_title('End-Node Queue Length by OD Flow')
    ax.set_ylim(0, 50)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, alpha=0.3)
    ax.legend(
        loc='best',
        fontsize=label_fontsize,
        frameon=False
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return plot_data


def main():
    parser = argparse.ArgumentParser(description='从仿真 JSON 生成分析图表。')
    parser.add_argument('input', type=Path, nargs='?', help='要分析的 JSON 文件')
    args = parser.parse_args()

    json_filename = args.input or DATA_DIR / 'New_toy_BE_fullconnected_UM_noise.json'
    json_data = load_monitor_json(json_filename)
    if not json_data or not json_data.get('timestamps'):
        parser.error(f'无法读取包含时间序列的仿真 JSON 文件 {json_filename.resolve()}')

    # 使用兼容的重建函数
    monitor = rebuild_monitor_from_json_data(json_data)
    
    logger.info(f"成功从JSON恢复监控数据，包含 {len(monitor.all_packets)} 架无人机记录")
    
    # 现在可以直接使用所有的绘图函数了！
    print("开始绘制图表...")
    
    try:
        monitor.plot_link_loads_by_type()
        print("✅ 链路负载图绘制完成")
    except Exception as e:
        print(f"❌ 链路负载图绘制失败: {e}")

    try:
        plot_backbone_link_loads(monitor)
        print("✅ 每条 backbone link 的 load 图绘制完成: backbone_link_loads_by_direction.png")
    except Exception as e:
        print(f"❌ 每条 backbone link 的 load 图绘制失败: {e}")
    
    try:
        monitor.plot_edge_router_queue_lengths()
        print("✅ 边缘路由器队列图绘制完成")
    except Exception as e:
        print(f"❌ 边缘路由器队列图绘制失败: {e}")

    plot_endpoint_queue_lengths_by_region(monitor)
    print("✅ 区域End Node队列图已保存为 endpoint_queue_lengths_by_region.png")

    flow_queue_plot = plot_endpoint_flow_queues_by_region(monitor)
    if flow_queue_plot is not None:
        print("✅ OD End Node队列图已保存为 endpoint_flow_queues_by_region.png")
    
    # 添加队列时间分析
    try:
        queue_analysis = analyze_queue_times(monitor, save_plots=True)
        print("✅ 队列时间分析完成")
    except Exception as e:
        print(f"❌ 队列时间分析失败: {e}")

    try:
        queue_stats = plot_queue_time_over_simulation(monitor, save_plots=True, figsize=(12, 8))
        if queue_stats:
            print("✅ 独立队列时间图绘制完成")
            print(f"📊 仿真统计: {queue_stats['simulation_duration']:.0f}秒, "
                 f"{queue_stats['total_drones']}架无人机, "
                 f"平均队列时间{queue_stats['avg_queue_time']:.3f}秒")
        else:
            print("❌ 独立队列时间图绘制失败")
    except Exception as e:
        print(f"❌ 独立队列时间图绘制失败: {e}")
    
    try:
        plot_journey_time_scatter(monitor, save_path='journey_time_scatter.png')
        print("✅ Journey time 散点图绘制完成")
    except Exception as e:
        print(f"❌ Journey time 散点图绘制失败: {e}")
    
    # 新增：绘制生成率曲线
    try:
        success = plot_generation_rate_from_monitor(monitor, save_plots=True)
        if success:
            print("✅ 生成率曲线重绘完成")
        else:
            print("❌ 生成率曲线重绘失败")
    except Exception as e:
        print(f"❌ 生成率曲线重绘失败: {e}")

    # 新增：绘制旅程时间分布
    try:
        plot_journey_time_distribution(monitor, save_path='journey_time_distribution.png')
        print("✅ 旅程时间分布图绘制完成")
    except Exception as e:
        print(f"❌ 旅程时间分布图绘制失败: {e}")

        # 单个策略的偏差分析
    try:
        deviation_stats = plot_journey_delay_deviation(monitor, save_path='journey_delay_deviation.png')
        print("✅ 延迟偏差图绘制完成")
    except Exception as e:
        print(f"❌ 延迟偏差图绘制失败: {e}")

        
    # 输出基本统计信息
    print(f"\n📊 基本统计信息:")
    print(f"   模拟时长: {monitor.timestamps[-1] - monitor.timestamps[0]:.1f} 秒")
    print(f"   数据点数: {len(monitor.timestamps)}")
    print(f"   总无人机数: {len(monitor.all_packets)}")
    print(f"   预订失败数: {monitor.failed_booking_count}")
    
    completed = [p for p in monitor.all_packets if hasattr(p, 'is_completed') and p.is_completed]
    print(f"   已完成无人机: {len(completed)}/{len(monitor.all_packets)}")

# def main():
#     """批量处理多个仿真结果文件 - 只生成指定的三种图表"""
#     import os
    
#     # 创建输出文件夹
#     output_dir = 'analysis_results'
#     os.makedirs(output_dir, exist_ok=True)
#     print(f"📁 所有图片将保存到: {output_dir}/")
    
#     print("="*80)
#     print("开始批量处理仿真结果（仅生成3种图表）")
#     print("="*80)
    
#     # ========== 配置1: test_toy 系列 ==========
#     toy_configs = {
#         'strategies': ['TB_OT', 'BE'],
#         'load_levels': ['0065', '010', '015'],
#         'base_name': 'test_toy',
#         'topology': 'fullconnected',
#         'filename_template': '{base_name}_{strategy}_{topology}_{load}.json'
#     }
    
#     # ========== 处理 test_toy 系列 ==========
#     print("\n" + "🚁"*40)
#     print("处理 test_toy 系列文件")
#     print("🚁"*40)
    
#     for strategy in toy_configs['strategies']:
#         for load in toy_configs['load_levels']:
#             json_filename = toy_configs['filename_template'].format(
#                 base_name=toy_configs['base_name'],
#                 strategy=strategy,
#                 topology=toy_configs['topology'],
#                 load=load
#             )
#             save_prefix = f"{strategy}_{toy_configs['topology']}_{load}"
            
#             process_single_file(json_filename, save_prefix, output_dir)
    
#     # ========== 完成总结 ==========
#     print("\n" + "="*80)
#     print("✅ 所有处理完成！")
#     print("="*80)
    
#     # 列出生成的所有图片
#     import glob
#     png_files = sorted(glob.glob(os.path.join(output_dir, '*.png')))
    
#     print(f"\n📁 生成的图片文件（共 {len(png_files)} 个）：")
    
#     # 按类型分组显示
#     toy_files = [f for f in png_files if 'fullconnected' in f]
#     if toy_files:
#         print(f"\n  【test_toy 系列】({len(toy_files)} 个):")
#         for i, f in enumerate(toy_files, 1):
#             file_size = os.path.getsize(f) / 1024
#             basename = os.path.basename(f)
#             print(f"    {i:2d}. {basename:<55s} ({file_size:>7.1f} KB)")
    
#     print(f"\n💡 所有图片已保存到文件夹: {output_dir}/")


# def process_single_file(json_filename, save_prefix, output_dir):
#     """处理单个JSON文件并生成三种图表"""
#     import os
    
#     print(f"\n{'='*80}")
#     print(f"📂 正在处理: {json_filename}")
#     print(f"{'='*80}")
    
#     try:
#         # 加载JSON数据
#         json_data = load_monitor_json(json_filename)
        
#         if not json_data:
#             print(f"❌ 无法加载文件: {json_filename}")
#             return
        
#         # 重建monitor对象
#         monitor = rebuild_monitor_from_json_data(json_data)
        
#         print(f"✅ 成功加载 {len(monitor.all_packets)} 架无人机记录")
        
#         # ========== 只绘制指定的三种图 ==========
        
#         # 1. 边缘路由器队列图
#         try:
#             print("📊 正在绘制边缘路由器队列图...")
#             monitor.plot_edge_router_queue_lengths()
#             # 移动生成的文件到目标文件夹
#             if os.path.exists('edge_router_buffers_analysis.png'):
#                 new_path = os.path.join(output_dir, f'{save_prefix}_router_queues.png')
#                 os.rename('edge_router_buffers_analysis.png', new_path)
#                 print(f"   ✅ 已保存: {new_path}")
#         except Exception as e:
#             print(f"   ❌ 失败: {e}")
        
#         # 2. 队列时间随仿真时间变化图
#         try:
#             print("📊 正在绘制队列时间演化图...")
#             plot_queue_time_over_simulation(monitor, save_plots=True)
#             # 移动生成的文件到目标文件夹
#             if os.path.exists('queue_time_over_simulation.png'):
#                 new_path = os.path.join(output_dir, f'{save_prefix}_queue_evolution.png')
#                 os.rename('queue_time_over_simulation.png', new_path)
#                 print(f"   ✅ 已保存: {new_path}")
#         except Exception as e:
#             print(f"   ❌ 失败: {e}")
        
#         # 3. 延迟偏差图（会生成两个文件）
#         try:
#             print("📊 正在绘制延迟偏差图...")
#             deviation_path = os.path.join(output_dir, f'{save_prefix}_delay.png')
#             plot_journey_delay_deviation(monitor, save_path=deviation_path)
#             # 这会在 output_dir 中生成：
#             # - {save_prefix}_delay_deviation.png
#             # - {save_prefix}_delay_comparison.png
#             print(f"   ✅ 已保存: {save_prefix}_delay_deviation.png")
#             print(f"   ✅ 已保存: {save_prefix}_delay_comparison.png")
#         except Exception as e:
#             print(f"   ❌ 失败: {e}")
        
#         # 输出统计信息
#         completed = [p for p in monitor.all_packets 
#                    if getattr(p, 'is_completed', False)]
#         print(f"\n📊 {save_prefix} 统计:")
#         print(f"   总无人机: {len(monitor.all_packets)}")
#         print(f"   已完成: {len(completed)}")
#         print(f"   完成率: {len(completed)/len(monitor.all_packets)*100:.1f}%")
        
#     except Exception as e:
#         print(f"❌ 处理 {json_filename} 时发生错误: {e}")
#         import traceback
#         traceback.print_exc()


if __name__ == "__main__":
    main()

