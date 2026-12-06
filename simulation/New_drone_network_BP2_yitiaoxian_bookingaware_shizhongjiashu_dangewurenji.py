import heapq
import itertools
import math
import random
import time
from collections import defaultdict, deque
import logging
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd  # 新增
import seaborn as sns  # 新增
import datetime


class SimulationClock:
    """Simulation time that can advance faster than wall-clock time."""

    def __init__(self):
        self._scale = 1.0
        self._real_start = None
        self._simulation_start = None

    def start(self, scale):
        if not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("time_scale must be a finite number greater than 0")

        self._scale = scale
        self._real_start = time.monotonic()
        self._simulation_start = time.time()
        return self._simulation_start

    def time(self):
        if self._real_start is None:
            return time.time()
        elapsed = time.monotonic() - self._real_start
        return self._simulation_start + elapsed * self._scale

    def sleep(self, simulation_seconds):
        time.sleep(simulation_seconds / self._scale)

    def stop(self):
        self._real_start = None
        self._simulation_start = None


simulation_clock = SimulationClock()

# 代码改进记录：endnode等待，加平滑处理时窗。主要


#尝试1：优化process_buffer方法
# 每次网络更新周期中，路由器只处理缓冲区中的第一个数据包。
# 如果队首数据包无法转发(因为下一跳链路满载)，后面所有数据包都会被阻塞，
# 即使它们可能有不同的目的地和可用的链路。

# 改进2：优化无人机的计数，追踪功能。

# 改进3：在monitor里面添加了全局的无人机容器，方便模拟结束后，追踪所有无人机的状态。

# 修复4：修复无人机飞行时间、排队时间的搜集功能

# 改进5：增加记录无人机的预设路径功能，方便后续分析

# 修复6：修复edgrouter无法作为区域内转发的中继router的问题

# 修复7：修复了无人机的实际路径出现的跳点bug（在尝试上述分析后，发现在无人机的实际路径中会出现遗漏
# 访问节点的问题，分析代码后，修复了该问题）


# 改进8：分别在create_network和monitor下面修改了topology的可视化

# 改进9：on time slot 转发

# 改进10：预定失败的飞机在endnode排队

# 改进11：实现不同topology的测试, 修改了travel_time_estimate 的计算方法，能够控制精确度。

# 改进12：修复了预定系统超额预定的Bug

# 改进13：调整无人机的发出时间，来适应预定的时间窗口



# 配置日志（只写文件，不打印到终端）
logger = logging.getLogger('DroneNetwork')
logger.setLevel(logging.INFO)
logger.propagate = False  # 阻止传播到 root logger（终端）

# 创建带时间戳的唯一日志文件名
log_filename = f"drone_network_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

# 创建文件处理器并设置格式
file_handler = logging.FileHandler(log_filename)
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))

# 只添加文件处理器，不添加终端处理器
logger.addHandler(file_handler)

logger.info(f"日志保存到文件: {log_filename}")


class NetworkMonitor:
    """网络监控类，用于收集和可视化网络状态数据"""
    def __init__(self, network=None):
        # 时间点数组
        self.timestamps = []
        # 链路负载数据 {link_id: [负载值列表]}
        self.link_loads = defaultdict(list)
        # 终端节点缓存数据 {node_id: [缓存包数量列表]}
        self.node_queues = defaultdict(list)
        # 端点队列按有向 OD 汇总 {源区域: {目标区域: [每个采样点的排队数]}}
        self.endpoint_flow_queues = {}
        # 路由器缓冲区数据
        self.router_buffers = defaultdict(list)
        # EdgeRouter per-link 队列数据 {"g1->g2": [长度列表], ...}
        self.edge_router_link_buffers = defaultdict(list)
        # 添加无人机收集容器
        self.all_packets = []  # 存储所有无人机引用
        self.packet_ids = set()  # 用于快速检查是否已收集特定无人机
        # 存储网络引用
        self.network = network
        self.failed_bookings = []

        self.fixed_ylim = {
            'terminal':   None,
            'router':     None,
            'edge_router':None,
        }

        
    def collect_data(self, network, timestamp):
        """收集当前时间点的网络状态数据"""
        self.timestamps.append(timestamp)
        current_flow_counts = {}
        
        # 收集链路负载
        for link in network.all_links:
            load_percentage = link.current_load / link.capacity if link.capacity > 0 else 0
            self.link_loads[link.link_id].append(load_percentage)
        
        # 收集终端节点队列长度
        for node_id, node in network.all_nodes.items():
            if isinstance(node, EndNode):
                self.node_queues[node_id].append(len(node.queue))
                for packet in node.queue:
                    source_region_id = packet.source_region.region_id
                    destination_region_id = packet.destination_region.region_id
                    destination_counts = current_flow_counts.setdefault(source_region_id, {})
                    destination_counts[destination_region_id] = (
                        destination_counts.get(destination_region_id, 0) + 1
                    )
            elif isinstance(node, Router):
                self.router_buffers[node_id].append(len(node.buffer))
                # EdgeRouter: 扫描 buffer 按骨干链路下一跳分组统计
                if isinstance(node, EdgeRouter):
                    link_counts = defaultdict(int)
                    for pkt in node.buffer:
                        if pkt.route and pkt.destination.region != node.region:
                            next_hop = pkt.route[0]
                            if isinstance(next_hop, EdgeRouter):
                                queue_label = f"{node_id}->{next_hop.node_id}"
                                link_counts[queue_label] += 1
                    # 为所有已知骨干链路邻居记录队列长度（含 0）
                    for neighbor in node.neighbors:
                        if isinstance(neighbor, EdgeRouter):
                            queue_label = f"{node_id}->{neighbor.node_id}"
                            self.edge_router_link_buffers[queue_label].append(
                                link_counts.get(queue_label, 0)
                            )

        for source_region_id, destination_queues in self.endpoint_flow_queues.items():
            current_destinations = current_flow_counts.get(source_region_id, {})
            for destination_region_id, queue_lengths in destination_queues.items():
                queue_lengths.append(current_destinations.get(destination_region_id, 0))

        previous_sample_count = len(self.timestamps) - 1
        for source_region_id, destination_counts in current_flow_counts.items():
            destination_queues = self.endpoint_flow_queues.setdefault(source_region_id, {})
            for destination_region_id, queue_count in destination_counts.items():
                if destination_region_id not in destination_queues:
                    destination_queues[destination_region_id] = (
                        [0] * previous_sample_count + [queue_count]
                    )

    def add_packet(self, packet):
        """添加无人机到监控列表（避免重复）"""
        if packet.packet_id not in self.packet_ids:
            self.all_packets.append(packet)
            self.packet_ids.add(packet.packet_id)
            return True
        return False
    
    def format_route_with_links(self, nodes, links):
        """格式化包含节点和链路的路由信息"""
        if not nodes:
            return "无路由信息"
        
        result = []
        # 添加起始节点
        result.append(nodes[0].node_id)
        
        # 交替添加链路和节点
        for i in range(len(links)):
            result.append(f"→[{links[i].link_id}]→")
            result.append(nodes[i + 1].node_id)
            
        return " ".join(result)   

    def format_actual_path(self, nodes, links):
        """格式化实际行走路径"""
        if not nodes:
            return "未开始旅程"
        
        result = []
        # 添加起始节点
        result.append(nodes[0].node_id)
        
        # 交替添加链路和节点
        for i in range(len(links)):
            if i < len(nodes) - 1:
                result.append(f"→[{links[i].link_id}]→")
                result.append(nodes[i + 1].node_id)
            
        return " ".join(result)
    
    def export_to_excel(self, filename='drone_data.xlsx'):
        """将收集的所有无人机数据导出到Excel"""
        try:
            import pandas as pd
            
            # 准备无人机数据
            data = []
            for packet in self.all_packets:
                            # 格式化路径信息
                initial_route_str = self.format_route_with_links(packet.initial_route_nodes, packet.initial_route_links)
                
                actual_nodes = packet.actual_path_nodes
                actual_links = packet.actual_path_links
                actual_route_str = self.format_actual_path(actual_nodes, actual_links)

                # 基本属性
                packet_data = {
                    # 现有的基本属性...
                    "packet_id": packet.packet_id,
                    "source": packet.source.node_id,
                    "source_region": packet.source_region.region_id,  # 添加源区域
                    "destination": packet.destination.node_id,
                    "destination_region": packet.destination_region.region_id,  # 添加目标区域
                    "is_inter_region": packet.source_region != packet.destination_region,  # 是否为区域间通信
                    
                    # 时间和状态信息
                    "creation_time": packet.creation_time,
                    "arrival_time": packet.arrival_time if packet.arrival_time else None,
                    "status": packet.current_location_type,
                    "current_container": packet.current_container_id,
                    "total_queue_time": packet.total_queue_time,
                    "total_flight_time": packet.total_flight_time,
                    "route_length": len(packet.route),

                    # 新增：路由信息
                    "initial_planned_route": initial_route_str,
                    "actual_traveled_route": actual_route_str,
                    "remaining_hops": len(packet.route),
                    "planned_hops": len(packet.initial_route_nodes) - 1 if packet.initial_route_nodes else 0,
                    "traveled_hops": len(packet.actual_path_nodes) - 1,
                }
                
                # 位置历史
                if packet.location_history:
                    packet_data["location_changes"] = len(packet.location_history)
                    packet_data["last_location_time"] = packet.location_history[-1][0]
                    packet_data["last_location_type"] = packet.location_history[-1][1]
                
                # 预定跟踪信息
                packet_data["booking_attempts"] = getattr(packet, 'booking_attempts', 0)
                packet_data["time_to_booking"] = getattr(packet, 'time_to_booking', None)
                
                data.append(packet_data)
                
            # 创建DataFrame
            df = pd.DataFrame(data)
            
            # 导出到Excel
            df.to_excel(filename, index=False)
            print(f"成功导出{len(data)}架无人机数据到{filename}")
            
            # 返回状态统计
            status_counts = df['status'].value_counts().to_dict()
            return status_counts
            
        except ImportError:
            print("需要安装pandas库来导出Excel")
            return None
        except Exception as e:
            print(f"导出Excel时出错: {e}")
            return None
    
    def plot_link_loads(self, top_n=None):
        """绘制链路负载随时间变化的图表"""
        plt.figure(figsize=(12, 8))
        
        # 如果指定了top_n，只绘制平均负载最高的几条链路
        if top_n and top_n < len(self.link_loads):
            # 计算每条链路的平均负载
            avg_loads = {link_id: sum(loads)/len(loads) for link_id, loads in self.link_loads.items()}
            top_links = sorted(avg_loads.items(), key=lambda x: x[1], reverse=True)[:top_n]
            link_ids = [link_id for link_id, _ in top_links]
        else:
            link_ids = self.link_loads.keys()
            
        for link_id in link_ids:
            plt.plot(self.timestamps, self.link_loads[link_id], label=f"Link {link_id}")
        
        plt.title("Link Loads Over Time")
        plt.xlabel("Time (seconds)")
        plt.ylabel("Load Percentage")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('link_loads.png', dpi=300)
        plt.show()

    def plot_link_loads_by_type(self):
        """分别绘制骨干网络和本地网络链路的平均负载，包含min-max范围"""
        import numpy as np
        
        # 收集链路数据并按类型分组
        backbone_links = {}  # 骨干网链路
        local_links = {}     # 本地链路
        
        # 遍历所有链路数据
        for link_id, loads in self.link_loads.items():
            # # 检查链路类型 - 查找链路连接的是否不同区域
            # is_backbone = False
            
            # # 寻找这个链路ID对应的实际链路对象
            # for link in self.network.all_links:
            #     if link.link_id == link_id:
            #         # 更直接地确认链路是否连接不同区域
            #         connected_regions = set()
                    
            #         for node in self.network.all_nodes.values():
            #             for neighbor, neighbor_link in node.neighbors.items():
            #                 if neighbor_link == link:
            #                     connected_regions.add(node.region.region_id)
                    
            #         # 如果链接不同区域，则为骨干链路
            #         if len(connected_regions) > 1:
            #             is_backbone = True
            #         break
            # 新逻辑：根据命名前缀直接分类（e_* 为骨干链路，l_* 为本地链路）
            lid = str(link_id)
            if lid.startswith('e'):
                is_backbone = True
            elif lid.startswith('l'):
                is_backbone = False
            else:
                # 未知前缀，默认按本地链路处理并给出一次性告警
                is_backbone = False
                try:
                    logger.warning(f"未识别的链路前缀: {link_id}，按本地链路处理")
                except Exception:
                    pass
            
            # 根据类型添加到对应的字典
            if is_backbone:
                backbone_links[link_id] = loads
            else:
                local_links[link_id] = loads
        
        plt.rcParams.update({'font.size': 16})
        
        # 计算统计数据的辅助函数
        def calculate_statistics(links_dict, timestamps):
            if not links_dict:
                return [], [], [], []
            
            # 确保所有数据长度一致
            min_length = min(len(loads) for loads in links_dict.values())
            time_points = timestamps[:min_length]
            
            avg_loads = []
            min_loads = []
            max_loads = []
            
            for t_idx in range(min_length):
                # 收集当前时间点所有链路的负载值
                current_loads = [loads[t_idx] for loads in links_dict.values()]
                
                if current_loads:
                    avg_loads.append(np.mean(current_loads))
                    min_loads.append(np.min(current_loads))
                    max_loads.append(np.max(current_loads))
                else:
                    avg_loads.append(0)
                    min_loads.append(0)
                    max_loads.append(0)
            
            return time_points, avg_loads, min_loads, max_loads
        
        # 1. 绘制骨干网链路平均负载
        plt.figure(figsize=(12, 8))
        
        time_points, avg_loads, min_loads, max_loads = calculate_statistics(backbone_links, self.timestamps)
        
        if time_points and avg_loads:
            # 绘制平均值曲线
            plt.plot(time_points, avg_loads, 'r-', linewidth=3, label='Average Load', zorder=3)
            
            # 绘制min-max范围（填充区域）
            plt.fill_between(time_points, min_loads, max_loads, 
                            color='red', alpha=0.2, label='Min-Max Range', zorder=1)
            
            # 绘制min和max曲线
            plt.plot(time_points, min_loads, 'r--', linewidth=1, alpha=0.7, label='Minimum Load', zorder=2)
            plt.plot(time_points, max_loads, 'r:', linewidth=1, alpha=0.7, label='Maximum Load', zorder=2)
            
            # 添加统计信息文本
            overall_avg = np.mean(avg_loads)
            overall_min = np.min(min_loads)
            overall_max = np.max(max_loads)
            
            # stats_text = f'Overall Statistics:\nAvg: {overall_avg:.3f}\nMin: {overall_min:.3f}\nMax: {overall_max:.3f}\nLinks: {len(backbone_links)}'
            # plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
            #         verticalalignment='top', bbox=dict(boxstyle="round,pad=0.5", facecolor='white', alpha=0.8),
            #         fontsize=12)
        else:
            plt.text(0.5, 0.5, "No backbone links data available", 
                    ha='center', va='center', transform=plt.gca().transAxes, fontsize=14)
        
        # plt.title("Backbone Network Links - Average Load with Min-Max Range", fontsize=18, fontweight='bold')
        plt.xlabel("Time (seconds)", fontsize=18)
        plt.ylabel("Link Usage", fontsize=18)
        plt.ylim(0, 1)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=18, loc='upper left')
        plt.tick_params(axis='both', labelsize=18)
        plt.tight_layout()
        plt.savefig('backbone_links_average_load.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 2. 绘制本地链路平均负载
        plt.figure(figsize=(14, 8))
        
        time_points, avg_loads, min_loads, max_loads = calculate_statistics(local_links, self.timestamps)
        
        if time_points and avg_loads:
            # 绘制平均值曲线
            plt.plot(time_points, avg_loads, 'b-', linewidth=3, label='Average Load', zorder=3)
            
            # 绘制min-max范围（填充区域）
            plt.fill_between(time_points, min_loads, max_loads, 
                            color='blue', alpha=0.2, label='Min-Max Range', zorder=1)
            
            # 绘制min和max曲线
            plt.plot(time_points, min_loads, 'b--', linewidth=1, alpha=0.7, label='Minimum Load', zorder=2)
            plt.plot(time_points, max_loads, 'b:', linewidth=1, alpha=0.7, label='Maximum Load', zorder=2)
            
            # 添加统计信息文本
            overall_avg = np.mean(avg_loads)
            overall_min = np.min(min_loads)
            overall_max = np.max(max_loads)
            
            stats_text = f'Overall Statistics:\nAvg: {overall_avg:.3f}\nMin: {overall_min:.3f}\nMax: {overall_max:.3f}\nLinks: {len(local_links)}'
            plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
                    verticalalignment='top', bbox=dict(boxstyle="round,pad=0.5", facecolor='white', alpha=0.8),
                    fontsize=12)
        else:
            plt.text(0.5, 0.5, "No local links data available", 
                    ha='center', va='center', transform=plt.gca().transAxes, fontsize=14)
        
        plt.title("Local Network Links - Average Load with Min-Max Range", fontsize=18, fontweight='bold')
        plt.xlabel("Time (seconds)", fontsize=16)
        plt.ylabel("Link Usage Percentage", fontsize=16)
        plt.ylim(0, 1)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=14)
        plt.tick_params(axis='both', labelsize=14)
        plt.tight_layout()
        plt.savefig('local_links_average_load.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 3. 可选：创建对比图
        plt.figure(figsize=(14, 8))
        
        # 重新计算两种类型的统计数据
        bb_time, bb_avg, bb_min, bb_max = calculate_statistics(backbone_links, self.timestamps)
        local_time, local_avg, local_min, local_max = calculate_statistics(local_links, self.timestamps)
        
        if bb_time and bb_avg:
            plt.plot(bb_time, bb_avg, 'r-', linewidth=3, label='Backbone Links (Avg)', zorder=3)
            plt.fill_between(bb_time, bb_min, bb_max, color='red', alpha=0.15, zorder=1)
        
        if local_time and local_avg:
            plt.plot(local_time, local_avg, 'b-', linewidth=3, label='Local Links (Avg)', zorder=3)
            plt.fill_between(local_time, local_min, local_max, color='blue', alpha=0.15, zorder=1)
        
        plt.title("Network Load Comparison: Backbone vs Local Links", fontsize=18, fontweight='bold')
        plt.xlabel("Time (seconds)", fontsize=16)
        plt.ylabel("Link Usage Percentage", fontsize=16)
        plt.ylim(0, 1)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=14)
        plt.tick_params(axis='both', labelsize=14)
        
        # 添加统计对比信息
        if bb_avg and local_avg:
            bb_overall_avg = np.mean(bb_avg)
            local_overall_avg = np.mean(local_avg)
            
            comparison_text = f'Average Load Comparison:\nBackbone: {bb_overall_avg:.3f} ({len(backbone_links)} links)\nLocal: {local_overall_avg:.3f} ({len(local_links)} links)'
            plt.text(0.98, 0.02, comparison_text, transform=plt.gca().transAxes, 
                    verticalalignment='bottom', horizontalalignment='right',
                    bbox=dict(boxstyle="round,pad=0.5", facecolor='white', alpha=0.8),
                    fontsize=12)
        
        plt.tight_layout()
        plt.savefig('network_load_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 打印统计信息到日志
        logger.info("=== 链路负载统计总结 ===")
        if backbone_links and bb_avg:
            logger.info(f"骨干网链路 ({len(backbone_links)}条):")
            logger.info(f"  平均负载: {np.mean(bb_avg):.3f}")
            logger.info(f"  最小负载: {np.min(bb_min):.3f}")
            logger.info(f"  最大负载: {np.max(bb_max):.3f}")
        
        if local_links and local_avg:
            logger.info(f"本地链路 ({len(local_links)}条):")
            logger.info(f"  平均负载: {np.mean(local_avg):.3f}")
            logger.info(f"  最小负载: {np.min(local_min):.3f}")
            logger.info(f"  最大负载: {np.max(local_max):.3f}")
   
    def plot_node_queues(self, top_n=None):
        """绘制终端节点队列长度随时间变化的图表，包含平均队列长度"""
        import numpy as np
        from matplotlib.ticker import MaxNLocator
        
        plt.rcParams.update({'font.size': 16})
        
        if not self.node_queues:
            logger.warning("没有终端节点队列数据")
            return
        
        # 创建2x1的子图布局
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12))
        
        # 筛选队列最长的几个节点
        if top_n and top_n < len(self.node_queues):
            avg_queues = {node_id: sum(lengths)/len(lengths) for node_id, lengths in self.node_queues.items()}
            top_nodes = sorted(avg_queues.items(), key=lambda x: x[1], reverse=True)[:top_n]
            node_ids = [node_id for node_id, _ in top_nodes]
            logger.info(f"显示队列最长的{top_n}个终端节点")
        else:
            node_ids = list(self.node_queues.keys())
        
        # 1. 上图：各个终端节点的队列长度
        colors = plt.cm.Set1(np.linspace(0, 1, len(node_ids)))
        
        for i, node_id in enumerate(node_ids):
            ax1.plot(self.timestamps, self.node_queues[node_id], 
                    label=f"End Node {node_id}", linewidth=2, color=colors[i])
        
        ax1.set_title("Individual End Node Queue Lengths Over Time", fontsize=18, fontweight='bold')
        ax1.set_ylabel("Queue Length", fontsize=16)
        ax1.grid(True, alpha=0.3)
        ax1.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax1.tick_params(axis='both', labelsize=14)
        
        # 调整图例显示
        if len(node_ids) > 8:
            ax1.legend(ncol=3, fontsize=12, loc='upper right')
        else:
            ax1.legend(fontsize=14, loc='upper right')
        
        # 2. 下图：平均队列长度和统计信息
        if self.node_queues and self.timestamps:
            # 计算每个时间点的平均、最小、最大队列长度
            min_length = min(len(queues) for queues in self.node_queues.values())
            time_points = self.timestamps[:min_length]
            
            avg_queues = []
            min_queues = []
            max_queues = []
            
            for t_idx in range(min_length):
                current_queues = [queues[t_idx] for queues in self.node_queues.values()]
                if current_queues:
                    avg_queues.append(np.mean(current_queues))
                    min_queues.append(np.min(current_queues))
                    max_queues.append(np.max(current_queues))
                else:
                    avg_queues.append(0)
                    min_queues.append(0)
                    max_queues.append(0)
            
            # 绘制平均队列长度
            ax2.plot(time_points, avg_queues, 'b-', linewidth=3, label='Average Queue Length', zorder=3)
            
            # 绘制min-max范围（填充区域）
            ax2.fill_between(time_points, min_queues, max_queues, 
                            color='blue', alpha=0.2, label='Min-Max Range', zorder=1)
            
            # 绘制min和max曲线
            ax2.plot(time_points, min_queues, 'b--', linewidth=1, alpha=0.7, label='Minimum Queue', zorder=2)
            ax2.plot(time_points, max_queues, 'b:', linewidth=1, alpha=0.7, label='Maximum Queue', zorder=2)
            
            # 添加统计信息文本
            overall_avg = np.mean(avg_queues)
            overall_min = np.min(min_queues)
            overall_max = np.max(max_queues)
            
            stats_text = f'Overall Statistics:\nAvg: {overall_avg:.2f}\nMin: {overall_min:.0f}\nMax: {overall_max:.0f}\nNodes: {len(self.node_queues)}'
            ax2.text(0.02, 0.98, stats_text, transform=ax2.transAxes, 
                    verticalalignment='top', bbox=dict(boxstyle="round,pad=0.5", facecolor='white', alpha=0.8),
                    fontsize=12)
        
        ax2.set_title("Average End Node Queue Length", fontsize=18, fontweight='bold')
        ax2.set_xlabel("Time (seconds)", fontsize=16)
        ax2.set_ylabel("Queue Length", fontsize=16)
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=14)
        ax2.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax2.tick_params(axis='both', labelsize=14)
        
        plt.tight_layout()
        plt.savefig('node_queues_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 打印统计信息到日志
        logger.info("=== 终端节点队列统计总结 ===")
        if self.node_queues:
            all_avg_queues = {node_id: np.mean(queues) for node_id, queues in self.node_queues.items()}
            sorted_nodes = sorted(all_avg_queues.items(), key=lambda x: x[1], reverse=True)
            
            logger.info(f"监控的终端节点数量: {len(self.node_queues)}")
            logger.info(f"总体平均队列长度: {np.mean(list(all_avg_queues.values())):.2f}")
            
            logger.info("队列最长的前5个节点:")
            for node_id, avg_queue in sorted_nodes[:5]:
                max_queue = max(self.node_queues[node_id])
                logger.info(f"  {node_id}: 平均 {avg_queue:.2f}, 最大 {max_queue}")
            
            logger.info("队列最短的前5个节点:")
            for node_id, avg_queue in sorted_nodes[-5:]:
                max_queue = max(self.node_queues[node_id])
                logger.info(f"  {node_id}: 平均 {avg_queue:.2f}, 最大 {max_queue}")


    def plot_drone_generation_by_region(self):
        """使用2x2布局绘制各区域内和区域间无人机进入网络的需求产生数量随时间的变化"""
        from matplotlib.gridspec import GridSpec
        
        # 创建2x2的布局，左侧占3份宽度，右侧占2份
        fig = plt.figure(figsize=(18, 12))
        gs = GridSpec(2, 5, figure=fig)
        
        # 左侧两个图占用较宽空间(各占3列)
        ax1 = fig.add_subplot(gs[0, 0:3])  # 左上：区域内无人机生成
        ax2 = fig.add_subplot(gs[1, 0:3])  # 左下：区域间无人机生成
        
        # 右侧两个图占用较窄空间(各占2列)
        ax3 = fig.add_subplot(gs[0, 3:5])  # 右上：区域内平均生成率
        ax4 = fig.add_subplot(gs[1, 3:5])  # 右下：区域间平均生成率
        
        plt.rcParams.update({'font.size': 16})  # 全局设置字体大小
        from matplotlib.ticker import MaxNLocator  # 导入整数刻度定位器
        
        # 初始化数据收集字典
        region_internal = {'R1': [], 'R2': [], 'R3': []}  # 区域内无人机数
        region_external = {'R1-R2': [], 'R1-R3': [], 'R2-R3': []}  # 区域间无人机数
        
        # 检查是否有足够的数据
        if not self.all_packets or not self.timestamps:
            logger.warning("没有足够的数据生成图表")
            return
        
        # 使用整个模拟时间范围
        min_time = self.timestamps[0]  # 模拟开始时间
        max_time = self.timestamps[-1]  # 模拟结束时间
        
        # 计算模拟开始的绝对时间戳
        if len(self.all_packets) > 0:
            first_packet_time = min(p.creation_time for p in self.all_packets)
            simulation_start_time = first_packet_time - self.timestamps[0]
        else:
            simulation_start_time = 0
                
        # 定义时间间隔(秒)
        time_interval = 30
        if max_time - min_time > 600:  # 如果模拟时间超过10分钟
            time_interval = 60  # 增大时间间隔
        
        # 创建时间区间
        time_bins = np.arange(min_time, max_time + time_interval, time_interval)
        
        # 初始化计数数组
        for region in region_internal:
            region_internal[region] = [0] * (len(time_bins) - 1)
        for region_pair in region_external:
            region_external[region_pair] = [0] * (len(time_bins) - 1)
        
        # 按创建时间统计无人机数量
        for packet in self.all_packets:
            relative_creation_time = packet.creation_time - simulation_start_time
            time_bin_idx = np.searchsorted(time_bins, relative_creation_time) - 1
            
            # 修复边界情况：确保所有有效的无人机都被计数
            if time_bin_idx < 0:
                time_bin_idx = 0
            elif time_bin_idx >= len(time_bins) - 1:
                time_bin_idx = len(time_bins) - 2

            source_region = packet.source_region.region_id
            dest_region = packet.destination_region.region_id
            
            if source_region == dest_region:
                region_internal[source_region][time_bin_idx] += 1
            else:
                if source_region > dest_region:
                    source_region, dest_region = dest_region, source_region
                region_pair = f"{source_region}-{dest_region}"
                region_external[region_pair][time_bin_idx] += 1
        
        # 为区域设置一致的颜色
        colors = {'R1': 'royalblue', 'R2': 'forestgreen', 'R3': 'firebrick'}
        colors_external = {'R1-R2': 'purple', 'R1-R3': 'orange', 'R2-R3': 'teal'}
        
        # 绘制柱状图并添加数值标签
        x_centers = []  # 存储每个时间区间的中心点
        
        for i in range(len(time_bins) - 1):
            x_center = time_bins[i] + time_interval / 2
            x_centers.append(x_center)

        # 在这之后，新增：统计每个 time_bin 中预订失败的无人机数
        failure_counts = [0] * (len(time_bins) - 1)
        for pkt in self.failed_bookings:
            # 以 creation_time 近似失败时刻
            rel_time = pkt.creation_time - simulation_start_time
            bin_idx = np.searchsorted(time_bins, rel_time) - 1
            if 0 <= bin_idx < len(failure_counts):
                failure_counts[bin_idx] += 1        

        # 1. 左上：区域内无人机生成情况 - 使用堆叠柱状图
        ax1.set_title("Intra-Region Requests", fontsize=18)
        bar_width = time_interval * 0.8  # 柱宽为时间间隔的80%
        
        # 准备堆叠柱状图的数据
        bottom = np.zeros(len(x_centers))
        for region in ['R1', 'R2', 'R3']:
            values = np.array(region_internal[region])
            bars = ax1.bar(x_centers, values, width=bar_width, bottom=bottom,
                    label=f"{region}", color=colors[region], alpha=0.7)
            
            # 在每段柱子中间添加标签
            for i, (height, b) in enumerate(zip(values, bottom)):
                if height > 0:  # 只为非零值添加标签
                    ax1.text(x_centers[i], b + height/2, str(int(height)),
                            ha='center', va='center', fontsize=12,
                            color='white', fontweight='bold')
            
            # 更新底部位置用于下一个区域的堆叠
            bottom += values
        
        ax1.set_ylabel(f"Drones inputed per {time_interval}s", fontsize=18)
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='upper right', fontsize=16)
        ax1.tick_params(axis='both', labelsize=16)
        ax1.yaxis.set_major_locator(MaxNLocator(integer=True))  # 整数刻度

        # 2. 左下：区域间无人机生成情况 - 使用堆叠柱状图
        ax2.set_title("Inter-Region Requests", fontsize=18)
        
        # 为区域间堆叠柱状图准备数据
        bottom = np.zeros(len(x_centers))
        for pair in ['R1-R2', 'R1-R3', 'R2-R3']:
            values = np.array(region_external[pair])
            bars = ax2.bar(x_centers, values, width=bar_width, bottom=bottom,
                    label=f"{pair} (Successful entries)", color=colors_external[pair], alpha=0.7)
            
            # 在每段柱子中间添加标签
            for i, (height, b) in enumerate(zip(values, bottom)):
                if height > 0:  # 只为非零值添加标签
                    ax2.text(x_centers[i], b + height/2, str(int(height)),
                            ha='center', va='center', fontsize=12,
                            color='white', fontweight='bold')
            
            # 更新底部位置用于下一个区域对的堆叠
            bottom += values

        # “成功”总和
        success_sum = bottom.copy()
        # “总请求” = 成功 + 失败
        total_requests = success_sum + np.array(failure_counts)
        
        # 在 ax2 上叠加预订失败数折线
        ax2.plot(
            x_centers, failure_counts,
            color='red', marker='x', linestyle='--', linewidth=2,
            label='Rejected Requests (Booking Failures)'
        )

        # 叠加：总请求（蓝色圆点实线）
        ax2.plot(
            x_centers, total_requests,
            color='navy', marker='o', linestyle='-', linewidth=2,
            label='Total Requests'
        )
        
        ax2.set_xlabel("Time (seconds)", fontsize=18)
        ax2.set_ylabel(f"Drones per {time_interval}s", fontsize=18)
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=16)
        ax2.tick_params(axis='both', labelsize=16)
        ax2.yaxis.set_major_locator(MaxNLocator(integer=True))  # 整数刻度
        
        # 增加顶部空间，避免最高柱子标签被裁剪
        max_internal = np.max(np.sum([region_internal[r] for r in ['R1', 'R2', 'R3']], axis=0))
        ax1.set_ylim(0, max_internal * 1.5)   # 增加到1.5倍，留出更多顶部空间
        
        max_external = np.max(np.sum([region_external[p] for p in ['R1-R2', 'R1-R3', 'R2-R3']], axis=0))
        ax2.set_ylim(0, max_external * 2.3)   # 增加到1.5倍，留出更多顶部空间
        
        # 明确设置X轴范围
        for ax in [ax1, ax2]:
            ax.set_xlim(min_time - bar_width/2, max_time + bar_width/2)
        
        # 3. 右上：区域内平均每分钟生成率（柱状图）
        # 计算每个区域的平均每分钟生成率
        total_minutes = (max_time - min_time) / 60
        avg_per_minute_internal = {}
        for region in ['R1', 'R2', 'R3']:
            total_drones = sum(region_internal[region])
            avg_per_minute_internal[region] = total_drones / total_minutes if total_minutes > 0 else 0
        
        regions = ['R1', 'R2', 'R3']
        values = [avg_per_minute_internal[r] for r in regions]
        
        bars = ax3.bar(regions, values, color=[colors[r] for r in regions], alpha=0.8, width=0.6)
        
        # 在柱子上方添加数值标签
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2, height * 1.05, 
                    f'{height:.2f}', ha='center', va='bottom', fontsize=14)
        
        ax3.set_title("Avg Intra-Region Drone Entries", fontsize=18)
        ax3.set_ylabel("Drones per Minute", fontsize=18)
        ax3.grid(True, axis='y', alpha=0.3)
        ax3.set_ylim(0, max(values) * 1.3 if values else 1)  # 留出30%顶部空间
        
        # 4. 右下：区域间平均每分钟生成率（柱状图）
        avg_per_minute_external = {}
        for pair in ['R1-R2', 'R1-R3', 'R2-R3']:
            total_drones = sum(region_external[pair])
            avg_per_minute_external[pair] = total_drones / total_minutes if total_minutes > 0 else 0
        
        pairs = ['R1-R2', 'R1-R3', 'R2-R3']
        values = [avg_per_minute_external[p] for p in pairs]
        
        bars = ax4.bar(pairs, values, color=[colors_external[p] for p in pairs], alpha=0.8, width=0.6)
        
        # 在柱子上方添加数值标签
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2, height * 1.05, 
                    f'{height:.2f}', ha='center', va='bottom', fontsize=14)
        
        ax4.set_title("Avg Inter-Region Drone Entries", fontsize=18)
        ax4.set_ylabel("Drones per Minute", fontsize=18)
        ax4.grid(True, axis='y', alpha=0.3)
        ax4.set_ylim(0, max(values) * 1.3 if values else 1)  # 留出30%顶部空间

        # 在图表上方添加总计信息
        total_internal = sum(sum(counts) for counts in region_internal.values())
        total_external = sum(sum(counts) for counts in region_external.values())
        
        fig.suptitle(
            f"Total Successful Entries: {total_internal + total_external}  "
            f"(Intra-Region: {total_internal}, Inter-Region: {total_external})",
             fontsize=20, y=0.98)
        
        plt.tight_layout(rect=[0, 0, 1, 0.95])  # 为顶部标题留出空间
        plt.savefig('drone_generation_analysis.png', dpi=300)
        plt.show()
    
    def plot_comprehensive_drone_generation(self):
        """综合展示无人机生成情况：累积曲线和平均生成率"""
        plt.rcParams.update({'font.size': 14})  # 全局设置字体大小
        
        # 检查数据
        if not self.all_packets or not self.timestamps:
            logger.warning("没有足够的数据生成图表")
            return
        
        # 计算模拟开始的绝对时间戳
        if len(self.all_packets) > 0:
            first_packet_time = min(p.creation_time for p in self.all_packets)
            simulation_start_time = first_packet_time - self.timestamps[0]
        else:
            simulation_start_time = 0
        
        # 按区域初始化累计计数器
        cumulative_counts = {
            'internal': {'R1': 0, 'R2': 0, 'R3': 0},
            'external': {'R1-R2': 0, 'R1-R3': 0, 'R2-R3': 0}
        }
        
        # 计算总模拟时间（分钟）
        total_minutes = (self.timestamps[-1] - self.timestamps[0]) / 60
        
        # 准备数据结构记录每个时间点的累计值
        time_points = sorted(self.timestamps)
        region_data = {
            'times': time_points,
            'internal': {'R1': [0] * len(time_points), 
                        'R2': [0] * len(time_points), 
                        'R3': [0] * len(time_points)},
            'external': {'R1-R2': [0] * len(time_points), 
                        'R1-R3': [0] * len(time_points), 
                        'R2-R3': [0] * len(time_points)}
        }
        
        # 按创建时间排序所有包
        sorted_packets = sorted(self.all_packets, key=lambda p: p.creation_time)
        
        # 计算累计生成数量
        time_idx = 0
        for packet in sorted_packets:
            relative_time = packet.creation_time - simulation_start_time
            
            # 找到当前包对应的时间点索引
            while time_idx < len(time_points) and relative_time > time_points[time_idx]:
                time_idx += 1
                
            # 如果已经超出所有时间点，跳出循环
            if time_idx >= len(time_points):
                break
                
            # 更新累计计数
            source_region_id = packet.source_region.region_id
            dest_region_id = packet.destination_region.region_id

            if source_region_id == dest_region_id:
                # 区域内无人机
                cumulative_counts['internal'][source_region_id] += 1
            else:
                # 区域间无人机
                # 规范化区域对顺序，但使用新变量避免影响原始区域ID
                if source_region_id > dest_region_id:
                    pair_first, pair_second = dest_region_id, source_region_id
                else:
                    pair_first, pair_second = source_region_id, dest_region_id
                region_pair = f"{pair_first}-{pair_second}"
                cumulative_counts['external'][region_pair] += 1
            
            # 将当前累计值填入对应时间点及之后的所有时间点
            for i in range(time_idx, len(time_points)):
                for region in cumulative_counts['internal']:
                    region_data['internal'][region][i] = cumulative_counts['internal'][region]
                for pair in cumulative_counts['external']:
                    region_data['external'][pair][i] = cumulative_counts['external'][pair]
        
        # 计算每分钟平均生成率
        avg_per_minute = {
            'internal': {region: region_data['internal'][region][-1] / total_minutes 
                        for region in ['R1', 'R2', 'R3']},
            'external': {pair: region_data['external'][pair][-1] / total_minutes 
                        for pair in ['R1-R2', 'R1-R3', 'R2-R3']}
        }
        
        # 创建2x2布局，左侧宽一些(3:2比例)
        fig = plt.figure(figsize=(18, 12))
        from matplotlib.gridspec import GridSpec
        gs = GridSpec(2, 5, figure=fig)
        
        # 左侧两个累计曲线图（各占3列）
        ax1 = fig.add_subplot(gs[0, 0:3])
        ax2 = fig.add_subplot(gs[1, 0:3], sharex=ax1)
        
        # 右侧两个平均生成率柱状图（各占2列）
        ax3 = fig.add_subplot(gs[0, 3:5])
        ax4 = fig.add_subplot(gs[1, 3:5])
        
        # 定义颜色方案
        colors = {'R1': 'royalblue', 'R2': 'forestgreen', 'R3': 'firebrick'}
        colors_external = {'R1-R2': 'purple', 'R1-R3': 'orange', 'R2-R3': 'teal'}
        
        # 1. 左上：区域内无人机累计生成图
        for region in ['R1', 'R2', 'R3']:
            ax1.plot(region_data['times'], region_data['internal'][region], 
                '-', color=colors[region], linewidth=3, label=f"{region} Internal")
        
        ax1.set_title("Cumulative Intra-Region Drone Generation", fontsize=16)
        ax1.set_ylabel("Total Drones", fontsize=14)
        ax1.grid(True)
        ax1.legend(loc='upper left', fontsize=12)
        
    # 改进：添加末端标注，垂直错开并添加颜色框
        offsets = {'R1': -95, 'R2': -120, 'R3': -130}  # 垂直错开的偏移量
        for region in ['R1', 'R2', 'R3']:
            final_count = region_data['internal'][region][-1]
            ax1.annotate(f"{region}: {final_count}", 
                    xy=(region_data['times'][-1], final_count),
                    xytext=(-40, offsets[region]), textcoords='offset points',
                    fontsize=15, va='center', ha='right',
                    bbox=dict(boxstyle="round,pad=0.3", fc=colors[region], alpha=0.3),
                    arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.2"))
            
        # 2. 左下：区域间无人机累计生成图
        for pair in ['R1-R2', 'R1-R3', 'R2-R3']:
            ax2.plot(region_data['times'], region_data['external'][pair], 
                '-', color=colors_external[pair], linewidth=3, label=pair)
        
        ax2.set_title("Cumulative Inter-Region Drone Generation", fontsize=16)
        ax2.set_xlabel("Time (seconds)", fontsize=15)
        ax2.set_ylabel("Total Drones", fontsize=15)
        ax2.grid(True)
        ax2.legend(loc='upper left', fontsize=15)
        
        # 添加末端标注
        offsets = {'R1-R2': -110, 'R1-R3': -120, 'R2-R3': -160}  # 垂直错开的偏移量
        for pair in ['R1-R2', 'R1-R3', 'R2-R3']:
            final_count = region_data['external'][pair][-1]
            ax2.annotate(f"{pair}: {final_count}", 
                    xy=(region_data['times'][-1], final_count),
                    xytext=(-60, offsets[pair]), textcoords='offset points',
                    fontsize=15, va='center', ha='right',
                    bbox=dict(boxstyle="round,pad=0.3", fc=colors_external[pair], alpha=0.3),
                    arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.2"))
        
    # 3. 右上：区域内每分钟平均生成率（柱状图）
        regions = ['R1', 'R2', 'R3']
        avg_values = [avg_per_minute['internal'][r] for r in regions]
        
        # 计算最大值，并设置适当的Y轴上限
        max_value = max(avg_values) if avg_values else 0
        y_limit = max_value * 1.4  # 预留40%的顶部空间
        
        bars = ax3.bar(regions, avg_values, color=[colors[r] for r in regions], alpha=0.8, width=0.7)
        
        ax3.set_title("Avg Intra-Region Generation Rate", fontsize=16)
        ax3.set_ylabel("Drones per Minute", fontsize=15)
        ax3.grid(True, axis='y', alpha=0.3)
        ax3.set_ylim(0, y_limit)  # 设置Y轴上限
        
        # 在柱子顶端添加数值标签，但位置更合理
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + (y_limit * 0.03),
                    f'{height:.2f}', ha='center', fontsize=15)
        
        # 4. 右下：区域间每分钟平均生成率（柱状图）- 同样调整
        pairs = ['R1-R2', 'R1-R3', 'R2-R3']
        avg_values_ext = [avg_per_minute['external'][p] for p in pairs]
        
        # 同样为右下图设置适当的Y轴范围
        max_value_ext = max(avg_values_ext) if avg_values_ext else 0
        y_limit_ext = max_value_ext * 1.4  # 预留40%的顶部空间
        
        bars = ax4.bar(pairs, avg_values_ext, color=[colors_external[p] for p in pairs], alpha=0.8, width=0.7)
        
        ax4.set_title("Avg Inter-Region Drone Generation Rate", fontsize=16)
        ax4.set_ylabel("Drones per Minute", fontsize=15)
        ax4.grid(True, axis='y', alpha=0.3)
        ax4.set_ylim(0, y_limit_ext)  # 设置Y轴上限
        
        # 调整后的标签位置
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + (y_limit_ext * 0.03),
                    f'{height:.2f}', ha='center', fontsize=15)
        
        # 添加总计信息
        total_internal = sum(region_data['internal'][r][-1] for r in ['R1', 'R2', 'R3'])
        total_external = sum(region_data['external'][p][-1] for p in ['R1-R2', 'R1-R3', 'R2-R3'])
        total_all = total_internal + total_external
        
        fig.suptitle(f"Drone Generation Analysis: Total {total_all} drones ({total_internal} internal, {total_external} external)", 
                    fontsize=18, y=0.98)
        
        plt.tight_layout(rect=[0, 0, 1, 0.95])  # 为顶部标题留出空间
        plt.savefig('drone_generation_comprehensive.png', dpi=300)
        plt.show()
        
        return region_data, avg_per_minute  # 返回数据以便其他分析使用

    def plot_edge_router_queue_lengths(self):
        """绘制每个EdgeRouter各条per-link队列的排队情况。
        
        同一个EdgeRouter的队列使用同一色系（深/浅），
        队列名称格式为 "g1->g2"。
        同时保留原有的总队列汇总图和平均图。
        """
        import numpy as np
        from matplotlib.ticker import MaxNLocator
        
        plt.rcParams.update({'font.size': 16})
        
        if not self.router_buffers:
            logger.warning("没有路由器缓冲区数据")
            return
        
        # 筛选出EdgeRouter总数据（节点ID以'g'开头）
        edge_router_data = {}
        for node_id, buffer_data in self.router_buffers.items():
            if node_id.startswith('g'):
                edge_router_data[node_id] = buffer_data
        
        if not edge_router_data:
            logger.warning("没有EdgeRouter缓冲区数据")
            return
        
        # ────────────────────────────────────────────────
        # 图1：Per-link 队列长度（核心新图）
        # ────────────────────────────────────────────────
        # 按 EdgeRouter 分组 per-link 队列
        router_groups = {}  # {"g1": ["g1->g2", "g1->g3"], ...}
        for queue_label in sorted(self.edge_router_link_buffers.keys()):
            router_id = queue_label.split('->')[0]
            if router_id not in router_groups:
                router_groups[router_id] = []
            router_groups[router_id].append(queue_label)
        
        if not router_groups:
            logger.warning("没有EdgeRouter per-link队列数据")
        else:
            fig1, ax1 = plt.subplots(figsize=(16, 8))
            
            # 为每个 EdgeRouter 分配一个基础色系
            base_cmap = plt.cm.tab10
            router_ids_sorted = sorted(router_groups.keys())
            router_color_map = {rid: base_cmap(i / max(len(router_ids_sorted), 1))
                                for i, rid in enumerate(router_ids_sorted)}
            
            # 同一 router 内不同队列的线型
            line_styles = ['-', '--', ':', '-.']
            alpha_levels = [1.0, 0.7, 0.5, 0.4]
            
            for router_id in router_ids_sorted:
                base_color = router_color_map[router_id]
                queue_labels = router_groups[router_id]
                
                for j, queue_label in enumerate(queue_labels):
                    queue_data = self.edge_router_link_buffers[queue_label]
                    ls = line_styles[j % len(line_styles)]
                    alpha = alpha_levels[j % len(alpha_levels)]
                    
                    plot_len = min(len(self.timestamps), len(queue_data))
                    
                    ax1.plot(
                        self.timestamps[:plot_len],
                        queue_data[:plot_len],
                        label=queue_label,
                        linewidth=2.5,
                        color=base_color,
                        linestyle=ls,
                        alpha=alpha,
                    )
            
            ax1.set_ylabel("Queue Length (drones)", fontsize=22)
            ax1.set_xlabel("Simulation (seconds)", fontsize=22)
            ax1.grid(True, alpha=0.3)
            ax1.yaxis.set_major_locator(MaxNLocator(integer=True))
            ax1.tick_params(axis='both', labelsize=18)
            ax1.set_ylim(0, 50)
            
            total_lines = sum(len(v) for v in router_groups.values())
            ncol = 2 if total_lines <= 6 else 3
            ax1.legend(fontsize=14, loc='upper left', ncol=ncol,
                       framealpha=0.9, edgecolor='gray')
            
            fig1.tight_layout()
            fig1.savefig('edge_router_perlink_queues.png', dpi=300, bbox_inches='tight')
            plt.show()
            plt.close(fig1)
        
        # ────────────────────────────────────────────────
        # 图2：各个EdgeRouter的总队列长度（保留原图）
        # ────────────────────────────────────────────────
        fig2, ax2 = plt.subplots(figsize=(16, 8))

        colors = plt.cm.Set1(np.linspace(0, 1, len(edge_router_data)))
        
        for i, (node_id, buffer_data) in enumerate(edge_router_data.items()):
            ax2.plot(self.timestamps, buffer_data, 
                    label=f"EdgeRouter {node_id}", linewidth=3, color=colors[i])
        
        ax2.set_ylabel("Total Queue Length (drones)", fontsize=22)
        ax2.set_xlabel("Simulation (seconds)", fontsize=22) 
        ax2.grid(True, alpha=0.3)
        ax2.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax2.tick_params(axis='both', labelsize=22)
        ax2.set_ylim(0, 50)
        
        if len(edge_router_data) > 4:
            ax2.legend(ncol=2, fontsize=22, loc='upper left')
        else:
            ax2.legend(fontsize=22, loc='upper left')

        fig2.tight_layout()
        fig2.savefig('edge_router_individual_queues.png', dpi=300, bbox_inches='tight')
        plt.show()
        plt.close(fig2)

        # ────────────────────────────────────────────────
        # 图3：平均队列长度和统计信息（保留原图）
        # ────────────────────────────────────────────────
        fig3, ax3 = plt.subplots(figsize=(16, 8))

        if edge_router_data and self.timestamps:
            min_length = min(len(buffer_data) for buffer_data in edge_router_data.values())
            time_points = self.timestamps[:min_length]
            
            avg_buffers = []
            min_buffers = []
            max_buffers = []
            
            for t_idx in range(min_length):
                current_buffers = [buffer_data[t_idx] for buffer_data in edge_router_data.values()]
                if current_buffers:
                    avg_buffers.append(np.mean(current_buffers))
                    min_buffers.append(np.min(current_buffers))
                    max_buffers.append(np.max(current_buffers))
                else:
                    avg_buffers.append(0)
                    min_buffers.append(0)
                    max_buffers.append(0)
            
            ax3.plot(time_points, avg_buffers, 'r-', linewidth=3, label='Average Buffer Length', zorder=3)
            
            ax3.fill_between(time_points, min_buffers, max_buffers, 
                            color='red', alpha=0.2, label='Min-Max Range', zorder=1)
            
            ax3.plot(time_points, min_buffers, 'r--', linewidth=1, alpha=0.7, label='Minimum Buffer', zorder=2)
            ax3.plot(time_points, max_buffers, 'r:', linewidth=1, alpha=0.7, label='Maximum Buffer', zorder=2)

        ax3.set_xlabel("Simulation (seconds)", fontsize=22)
        ax3.set_ylabel("Queue Length (drones)", fontsize=22)
        ax3.grid(True, alpha=0.3)
        ax3.legend(fontsize=22, loc='upper right')
        ax3.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax3.tick_params(axis='both', labelsize=22)
        ax3.set_ylim(0, 50)
        
        fig3.tight_layout()
        fig3.savefig('edge_router_avg_queue.png', dpi=300, bbox_inches='tight')
        plt.show()
        plt.close(fig3)
        
        # 打印统计信息到日志
        logger.info("=== EdgeRouter缓冲区统计总结 ===")
        if edge_router_data:
            all_avg_buffers = {node_id: np.mean(buffer_data) for node_id, buffer_data in edge_router_data.items()}
            sorted_routers = sorted(all_avg_buffers.items(), key=lambda x: x[1], reverse=True)
            
            logger.info(f"监控的EdgeRouter数量: {len(edge_router_data)}")
            logger.info(f"总体平均缓冲区长度: {np.mean(list(all_avg_buffers.values())):.2f}")
            
            logger.info("缓冲区最长的EdgeRouter:")
            for node_id, avg_buffer in sorted_routers:
                max_buffer = max(edge_router_data[node_id])
                logger.info(f"  {node_id}: 平均 {avg_buffer:.2f}, 最大 {max_buffer}")
        
        # Per-link 队列统计
        if self.edge_router_link_buffers:
            logger.info("=== Per-link 队列统计 ===")
            for queue_label in sorted(self.edge_router_link_buffers.keys()):
                data = self.edge_router_link_buffers[queue_label]
                if data:
                    logger.info(
                        f"  {queue_label}: 平均 {np.mean(data):.2f}, "
                        f"最大 {max(data)}, 最终 {data[-1]}"
                    )


    def plot_edge_router_collision_risk(self):
        """专门绘制EdgeRouter的碰撞风险"""
        plt.rcParams.update({'font.size': 16})  # 全局设置字体大小

        # 收集EdgeRouter数据
        edge_routers = {}
        
        # 分类收集EdgeRouter数据
        for node_id, node_data in self.router_buffers.items():
            if node_id.startswith("g"):  # EdgeRouter以"g"开头
                edge_routers[node_id] = node_data

        if not edge_routers:
            logger.warning("没有找到EdgeRouter数据")
            return

        # === 碰撞风险计算函数 ===
        def calculate_collision_risk(queue_lengths, node_type='edge_router'):
            """计算相对碰撞风险 (0-1范围)"""
            # EdgeRouter的理论最大容量
            max_capacity = 25  # 可以根据需要调整
            risk_values = []
            
            for n in queue_lengths:
                n = max(0, n)
                
                # 使用归一化的组合数风险
                max_pairs = max_capacity * (max_capacity - 1) / 2
                current_pairs = n * (n - 1) / 2
                
                if max_pairs > 0:
                    risk = current_pairs / max_pairs
                    # 添加非线性修正，强调高密度时的风险激增
                    risk = min(risk * (1 + risk), 1.0)
                else:
                    risk = 0
                    
                risk_values.append(risk)
            
            return risk_values

        # 计算EdgeRouter的碰撞风险
        edge_routers_collision = {}
        for node_id, buffer_data in edge_routers.items():
            edge_routers_collision[node_id] = calculate_collision_risk(buffer_data, 'edge_router')

        # 创建单独的碰撞风险图
        plt.figure(figsize=(14, 8))
        
        for node_id, collision_data in edge_routers_collision.items():
            plt.plot(self.timestamps, collision_data, label=node_id, linestyle='-', linewidth=3)
        
        plt.title("Edge Router Collision Risk", fontsize=20)
        plt.xlabel("Time (seconds)", fontsize=18)
        plt.ylabel("Relative Collision Risk", fontsize=18)
        plt.grid(True, alpha=0.3)
        
        # 固定Y轴范围为0-1
        plt.ylim(0, 1)
        plt.tick_params(axis='both', labelsize=16)
        
        # 图例设置
        if len(edge_routers_collision) > 6:
            plt.legend(ncol=2, fontsize=16, loc='upper right')
        else:
            plt.legend(ncol=3, fontsize=16, loc='upper right')
        
        plt.tight_layout()
        plt.savefig('edge_router_collision_risk.png', dpi=300, bbox_inches='tight')
        plt.show()            

    def plot_flight_queue_ratio(self, completed_packets):
        """Visualize the ratio analysis between drone flight time and queue time"""
        ratios = []
        packet_ids = []
        flight_times = []
        queue_times = []
        
        # Filter valid completed packets
        valid_packets = [p for p in completed_packets 
                        if p.total_flight_time > 0 and p.total_queue_time > 0]
        
        if not valid_packets:
            logger.warning("Not enough data to analyze flight time and queue time ratios")
            return
        
        # Collect data
        for packet in valid_packets:
            ratio = packet.total_flight_time / max(packet.total_queue_time, 0.001)  # Avoid division by zero
            ratios.append(ratio)
            packet_ids.append(packet.packet_id)
            flight_times.append(packet.total_flight_time)
            queue_times.append(packet.total_queue_time)
        
        # 1. Ratio distribution histogram
        plt.figure(figsize=(14, 8))
        plt.hist(ratios, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        plt.axvline(np.mean(ratios), color='red', linestyle='dashed', linewidth=2, 
                label=f'Average Ratio: {np.mean(ratios):.2f}')
        plt.title("Distribution of Drone Flight Time to Queue Time Ratio", fontsize=14)
        plt.xlabel("Ratio (Flight Time/Queue Time)", fontsize=12)
        plt.ylabel("Frequency", fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig('flight_queue_ratio_dist.png', dpi=300)
        plt.show()
        
        # 2. Scatter plot: Flight Time vs Queue Time
        plt.figure(figsize=(14, 8))
        plt.scatter(flight_times, queue_times, alpha=0.6, c=ratios, cmap='viridis')
        plt.colorbar(label='Flight Time/Queue Time Ratio')
        plt.title("Relationship Between Drone Flight Time and Queue Time", fontsize=14)
        plt.xlabel("Flight Time (seconds)", fontsize=12)
        plt.ylabel("Queue Time (seconds)", fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('flight_vs_queue_scatter.png', dpi=300)
        plt.show()
        
        # 3. Boxplot of ratios grouped by region pairs
        regions = []
        region_ratios = []
        
        for packet in valid_packets:
            regions.append(f"{packet.source.region.region_id}-{packet.destination.region.region_id}")
            region_ratios.append(packet.total_flight_time / max(packet.total_queue_time, 0.001))
        
        df = pd.DataFrame({'Region Pair': regions, 'Ratio': region_ratios})
        plt.figure(figsize=(14, 8))
        sns.boxplot(x='Region Pair', y='Ratio', data=df)
        plt.title("Flight Time/Queue Time Ratio Across Different Region Pairs", fontsize=14)
        plt.xlabel("Region Pair (Source-Destination)", fontsize=12)
        plt.ylabel("Ratio (Flight Time/Queue Time)", fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('region_ratio_boxplot.png', dpi=300)
        plt.show()


    def plot_network_heatmap(self, time_index=-1):
        """绘制网络负载热力图"""
        # 时间索引，默认为最后一个时间点
        if time_index < 0 or time_index >= len(self.timestamps):
            time_index = len(self.timestamps) - 1
            
        if time_index < 0:  # 没有数据
            logger.warning("没有可用的监控数据用于生成热力图")
            return
            
        # 创建一个新的图形
        plt.figure(figsize=(15, 12))
        G = nx.Graph()
        
        # 为不同类型的节点定义不同形状和颜色映射
        node_colors = {
            'EndNode': plt.cm.Blues,  # 蓝色调色板
            'Router': plt.cm.Greens,  # 绿色调色板
            'EdgeRouter': plt.cm.Reds  # 红色调色板
        }
        
        # 创建区域位置
        region_positions = {
            'R1': (0, 0),
            'R2': (10, 0),
            'R3': (5, 8)
        }
        
        # 存储节点和位置映射
        node_positions = {}
        edge_colors = []
        edge_widths = []
        
        # 添加所有节点到图
        for region_id, region in self.network.regions.items():
            base_x, base_y = region_positions[region_id]
            
            # 处理所有节点（终端节点、普通路由器、边缘路由器）
            for node_collection, node_type in [
                (region.end_nodes, 'EndNode'),
                ([r for r in region.routers if not isinstance(r, EdgeRouter)], 'Router'),
                ([region.edge_router] if region.edge_router else [], 'EdgeRouter')
            ]:
                for idx, node in enumerate(node_collection):
                    G.add_node(node, node_type=node_type)
                    
                    # 设置节点位置
                    if node_type == 'EndNode':
                        angle = 2 * np.pi * idx / len(region.end_nodes)
                        radius = 3
                        x = base_x + radius * np.cos(angle)
                        y = base_y + radius * np.sin(angle)
                    elif node_type == 'Router':
                        angle = 2 * np.pi * idx / len(node_collection)
                        radius = 1.5
                        x = base_x + radius * np.cos(angle)
                        y = base_y + radius * np.sin(angle)
                    else:  # EdgeRouter
                        x, y = base_x, base_y
                        
                    node_positions[node] = (x, y)
        
        # 添加所有链路并计算颜色
        for link in self.network.all_links:
            # 寻找这个链路连接的节点
            for node in G.nodes():
                for neighbor in node.neighbors:
                    if node.neighbors[neighbor] == link and neighbor in G.nodes() and node.node_id < neighbor.node_id:
                        # 获取链路负载
                        load_values = self.link_loads.get(link.link_id, [0])
                        load = load_values[min(time_index, len(load_values) - 1)]
                        
                        # 添加边并存储负载信息
                        G.add_edge(node, neighbor, load=load, capacity=link.capacity)
                        
                        # 根据负载设置颜色和宽度
                        norm_load = min(1.0, load)  # 归一化负载，最大为1
                        edge_colors.append(plt.cm.hot(norm_load))  # 热力图颜色
                        edge_widths.append(1 + 3 * norm_load)  # 宽度随负载增加
        
        # 绘制节点
        for node_type in ['EndNode', 'Router', 'EdgeRouter']:
            node_list = [node for node, data in G.nodes(data=True) if data.get('node_type') == node_type]
            
            # 获取节点负载/队列长度
            node_values = []
            for node in node_list:
                if node_type == 'EndNode':
                    values = self.node_queues.get(node.node_id, [0])
                    normalized_value = min(1.0, values[min(time_index, len(values) - 1)] / 10)  # 假设队列超过10就是满负载
                else:  # Router or EdgeRouter
                    values = self.router_buffers.get(node.node_id, [0]) 
                    normalized_value = min(1.0, values[min(time_index, len(values) - 1)] / 20)  # 假设缓冲区超过20就是满负载
                
                node_values.append(normalized_value)
            
            # 根据节点类型设置大小
            node_sizes = [300 if node_type == 'EndNode' else 450 if node_type == 'Router' else 600 for _ in node_list]
            
            # 使用对应颜色映射绘制节点
            if node_list:  # 确保有节点要绘制
                nx.draw_networkx_nodes(
                    G, node_positions, 
                    nodelist=node_list,
                    node_size=node_sizes,
                    node_color=node_values,
                    cmap=node_colors[node_type],
                    vmin=0, vmax=1
                )
        
        # 绘制边
        nx.draw_networkx_edges(
            G, node_positions,
            width=edge_widths,
            edge_color=edge_colors,
            alpha=0.7
        )
        
        # 绘制标签
        labels = {node: node.node_id for node in G.nodes()}
        nx.draw_networkx_labels(G, node_positions, labels=labels, font_size=9)
        
        # 添加图例和颜色条
        plt.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=plt.cm.hot), 
                    ax=plt.gca(), orientation='vertical', 
                    label='链路负载比例')
        
        plt.title(f'网络负载热力图 (时间点: {self.timestamps[time_index]:.1f}秒)')
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(f'network_heatmap_{time_index}.png', dpi=300)
        plt.show()

    def generate_network_animation(self, interval=5):
        """生成网络负载变化的GIF动画"""
        # 自定义节点位置（可以根据需要调整）
        custom_node_positions = {
            "n12": (0, 3.6),   # 手动指定终端节点的位置
            "n22": (23, -2),   # 调整n22位置到R2区域附近
            "n33": (43, -2),   # 调整n33位置到R3区域附近
            "n31": (37, 1.5),  # 手动调整n31位置
            "n32": (43, 2),    # 手动调整n32位置
        }
        try:
            from matplotlib.animation import FuncAnimation
            import os
            
            # 确保有足够的数据点
            if len(self.timestamps) < 2:
                logger.warning("数据点不足，无法生成动画")
                return
                
            # 创建图形 - 调整尺寸适应水平布局
            fig, ax = plt.subplots(figsize=(20, 8))
            
            sm = plt.cm.ScalarMappable(cmap=plt.cm.viridis, norm=plt.Normalize(vmin=0, vmax=1))
            sm.set_array([])
            cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.04)
            cbar.set_label('Load / Congestion Level')
    
            # 创建网络拓扑
            G = nx.Graph()
            
            # 初始化custom_node_positions为空字典（如果为None）
            if custom_node_positions is None:
                custom_node_positions = {}
            
            # 修改区域位置 - 水平排列
            region_positions = {
                'R1': (0, 0),      # 左侧
                'R2': (20, 0),     # 中间
                'R3': (40, 0)      # 右侧
            }
            
            # 存储节点和位置映射
            node_positions = {}
            
            for region_id, region in self.network.regions.items():
                base_x, base_y = region_positions[region_id]
                
                # ===== 保持原有的相对位置参数 =====
                endnode_angle_offset = 160  # 保持与plot_drone_network一致
                router_angle_offset = np.pi/2
                endnode_radius = 3
                router_radius = 1.5
                # ============================
                
                # 添加终端节点（围绕区域中心分布）
                for idx, node in enumerate(region.end_nodes):
                    G.add_node(node)
                    # 检查是否有自定义位置，否则使用计算位置
                    if node.node_id in custom_node_positions:
                        x, y = custom_node_positions[node.node_id]
                    else:
                        angle = endnode_angle_offset + 2 * np.pi * idx / len(region.end_nodes) if region.end_nodes else 0
                        x = base_x + endnode_radius * np.cos(angle)
                        y = base_y + endnode_radius * np.sin(angle)
                    node_positions[node] = (x, y)
                    
                # 添加路由器
                routers = [r for r in region.routers if not isinstance(r, EdgeRouter)]
                for idx, router in enumerate(routers):
                    G.add_node(router)
                    # 检查是否有自定义位置，否则使用计算位置
                    if router.node_id in custom_node_positions:
                        x, y = custom_node_positions[router.node_id]
                    else:
                        angle = router_angle_offset + 2 * np.pi * idx / max(len(routers), 1) if routers else 0
                        x = base_x + router_radius * np.cos(angle)
                        y = base_y + router_radius * np.sin(angle)
                    node_positions[router] = (x, y)
                    
                # 添加边缘路由器
                if region.edge_router:
                    G.add_node(region.edge_router)
                    # 检查是否有自定义位置，否则使用区域中心
                    if region.edge_router.node_id in custom_node_positions:
                        x, y = custom_node_positions[region.edge_router.node_id]
                    else:
                        x, y = base_x, base_y
                    node_positions[region.edge_router] = (x, y)
                    
            # 添加所有链路
            for link in self.network.all_links:
                for source_node in G.nodes():
                    for dest_node in source_node.neighbors:
                        if dest_node in G.nodes() and source_node.neighbors[dest_node] == link:
                            G.add_edge(source_node, dest_node)
            
            # 设置图形范围 - 调整适应水平布局
            ax.set_xlim([-8, 48])  # 更宽的X轴范围，适应新的水平布局
            ax.set_ylim([-8, 8])   # 调整Y轴范围
            ax.axis('off')
            
            # 标签和颜色映射准备
            labels = {node: node.node_id for node in G.nodes()}
            
            # 计算采样索引
            sample_indices = list(range(0, len(self.timestamps), max(1, int(interval / (self.timestamps[1] - self.timestamps[0])))))
            if len(sample_indices) == 0:
                logger.warning("没有足够的时间点生成动画")
                return
            if sample_indices[-1] != len(self.timestamps) - 1:
                sample_indices.append(len(self.timestamps) - 1)
                
            def update(frame_idx):
                # 清除之前的内容
                ax.clear()
                ax.set_xlim([-8, 48])  # 保持与设置的一致
                ax.set_ylim([-8, 8])
                ax.axis('off')
                
                time_idx = sample_indices[frame_idx]
                
                # 计算节点颜色
                node_colors = {}
                for node in G.nodes():
                    if isinstance(node, EndNode):
                        values = self.node_queues.get(node.node_id, [0])
                        value = values[min(time_idx, len(values) - 1)] if values else 0
                        normalized_value = min(value / 10, 1.0)
                        node_colors[node] = plt.cm.Blues(normalized_value)
                    elif isinstance(node, EdgeRouter):
                        values = self.router_buffers.get(node.node_id, [0])
                        value = values[min(time_idx, len(values) - 1)] if values else 0
                        normalized_value = min(value / 20, 1.0)
                        node_colors[node] = plt.cm.Reds(normalized_value)
                    else:  # 普通路由器
                        values = self.router_buffers.get(node.node_id, [0])
                        value = values[min(time_idx, len(values) - 1)] if values else 0
                        normalized_value = min(value / 20, 1.0)
                        node_colors[node] = plt.cm.Greens(normalized_value)
                
                # 绘制边
                for u, v in G.edges():
                    link = None
                    if v in u.neighbors:
                        link = u.neighbors[v]
                    elif u in v.neighbors:
                        link = v.neighbors[u]
                        
                    if link:
                        values = self.link_loads.get(link.link_id, [0])
                        load = values[min(time_idx, len(values) - 1)] if values else 0
                        norm_load = min(1.0, load)
                        
                        # 根据链路类型设置颜色和宽度
                        if u.region == v.region:  # 本地链路
                            base_color = plt.cm.viridis(norm_load)  # 使用热力图颜色
                            width = 1 + 2 * norm_load
                        else:  # 骨干链路
                            base_color = plt.cm.plasma(norm_load)  # 使用另一种热力图颜色
                            width = 1.5 + 3 * norm_load
                    else:
                        base_color = 'black'
                        width = 1

                    ax.plot([node_positions[u][0], node_positions[v][0]],
                        [node_positions[u][1], node_positions[v][1]],
                        c=base_color, lw=width, alpha=0.8)
                
                # 绘制节点
                for node_type, shape in [
                    (EndNode, 'o'),  # 终端节点用圆形
                    (EdgeRouter, 's'),  # 边缘路由器用正方形
                    (Router, '^')   # 普通路由器用三角形
                ]:
                    nodes = [n for n in G.nodes() if isinstance(n, node_type) and 
                            (not node_type == Router or not isinstance(n, EdgeRouter))]
                    
                    if not nodes:
                        continue
                        
                    colors = [node_colors[n] for n in nodes]
                    sizes = [700 if node_type == EndNode else 850 if node_type == Router else 900 for n in nodes]
                    
                    ax.scatter(
                        [node_positions[n][0] for n in nodes],
                        [node_positions[n][1] for n in nodes],
                        s=sizes, c=colors, marker=shape, alpha=0.8, edgecolors='black'
                    )
                
                # 绘制标签
                for node, (x, y) in node_positions.items():
                    ax.text(x, y, node.node_id, fontsize=12, ha='center', va='center')
                
                # 添加时间文本
                ax.text(0.02, 0.02, f"Simulation time: {self.timestamps[time_idx]:.1f}s",
                    transform=ax.transAxes, fontsize=12, bbox=dict(facecolor='white', alpha=0.7))
                
                # 添加图例
                legend_elements = [
                    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=plt.cm.Blues(0.7), 
                            markersize=10, label='Terminal Node'),
                    plt.Line2D([0], [0], marker='^', color='w', markerfacecolor=plt.cm.Greens(0.7), 
                            markersize=10, label='Router'),
                    plt.Line2D([0], [0], marker='s', color='w', markerfacecolor=plt.cm.Reds(0.7), 
                            markersize=10, label='Edge Router'),
                    plt.Line2D([0], [0], color=plt.cm.viridis(0.7), linewidth=2, label='Local Link'),
                    plt.Line2D([0], [0], color=plt.cm.plasma(0.7), linewidth=3, label='Backbone Link')
                ]
                ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
                
                # 必须返回空列表或艺术家对象列表
                return []
            
            # 创建动画 - 注意这里使用blit=False比较安全
            anim = FuncAnimation(
                fig, update, frames=len(sample_indices),
                interval=200, blit=False, repeat=True
            )
            
            # 确保至少有一帧
            if len(sample_indices) > 0:
                # 预先调用一次update以确保有内容
                update(0)
                
                # 保存为GIF
                anim.save('network_animation.gif', writer='pillow', fps=5, dpi=100)
                logger.info("Network animation saved as 'network_animation.gif'")
            else:
                logger.warning("No frames to save for animation")
            
            plt.close()
            
        except Exception as e:
            logger.error(f"Error generating animation: {e}")
            import traceback
            logger.error(traceback.format_exc())


        
class Packet:
    """数据包（无人机）类"""
    def __init__(self, packet_id, source, destination, creation_time):
        self.packet_id = packet_id        # 包ID
        self.source = source              # 源节点
        self.destination = destination    # 目标节点
        self.creation_time = creation_time  # 创建时间
        self.departure_time = creation_time  # 实际出发时间（可能晚于创建时间，用于在endnode等待）
        self.arrival_time = None          # 到达时间
        self.current_location = source    # 当前位置
        self.booked_slot = None           # 预订的时间槽
        self.hop_bookings = None          # 多跳预订信息列表
        self.route = []                   # 路由路径
        self.priority = 0                 # 优先级

        # 添加区域信息
        self.source_region = source.region      # 源区域
        self.destination_region = destination.region  # 目标区域

        # 添加位置追踪字段
        self.current_location_type = "queue"  # 位置类型：queue, buffer, transit, completed
        self.current_container_id = source.node_id  # 当前所在容器ID（节点ID或链路ID）
        self.location_history = [(creation_time, "created", source.node_id)]  # 位置历史记录

        # 添加时间跟踪字段
        self.queue_times = []  # 记录在路由器排队的时间段[(入队时间,出队时间),...]
        self.flight_times = [] # 记录在链路传输的时间段[(入链路时间,出链路时间),...]
        self.total_queue_time = 0  # 总排队时间
        self.total_flight_time = 0  # 总飞行时间

        # 新增：完整路由记录（不会被修改）
        self.initial_route_nodes = []     # 初始计划的完整节点路径
        self.initial_route_links = []     # 初始计划的完整链路路径
        
        # 新增：实际行走路径记录
        self.actual_path_nodes = [source] # 实际经过的节点（已包含源节点）
        self.actual_path_links = []       # 实际经过的链路
        
        # 新增：预定跟踪字段
        self.booking_attempts = 0         # 尝试预定time slot的次数
        self.booking_success_time = None  # 成功预定的时间戳
        self.time_to_booking = None       # 从创建到成功预定的时间（秒）

        
    def __str__(self):
        return f"无人机[{self.packet_id}]: {self.source} -> {self.destination}"
    
    def update_location(self, location_type, container_id):
        """更新无人机当前位置"""
        self.current_location_type = location_type
        self.current_container_id = container_id
        self.location_history.append((simulation_clock.time(), location_type, container_id))


    def save_initial_route(self):
        """在路由计算完成后保存初始完整路由"""
        if not self.route:
            return
            
        # 保存节点路由
        self.initial_route_nodes = [self.source] + self.route.copy()
        
        # 计算链路路由
        for i in range(len(self.initial_route_nodes) - 1):
            current_node = self.initial_route_nodes[i]
            next_node = self.initial_route_nodes[i+1]
            
            # 查找连接这两个节点的链路
            if next_node in current_node.neighbors:
                link = current_node.neighbors[next_node]
                self.initial_route_links.append(link)
    
    def record_node_visit(self, node):
        """记录实际访问的节点"""
        if not self.actual_path_nodes or self.actual_path_nodes[-1] != node:
            self.actual_path_nodes.append(node)
    
    def record_link_transit(self, link):
        """记录实际经过的链路"""
        self.actual_path_links.append(link)

class Node:
    """网络节点基类"""
    def __init__(self, node_id, region):
        self.node_id = node_id       # 节点ID
        self.region = region         # 所属区域
        self.neighbors = {}          # 邻居节点和链路
        
    def add_neighbor(self, node, link):
        """添加邻居节点和连接链路"""
        self.neighbors[node] = link
        
    def __str__(self):
        return f"节点[{self.node_id}]@区域{self.region.region_id}"

class Router(Node):
    """路由器类"""
    def __init__(self, node_id, region):
        super().__init__(node_id, region)
        self.routing_table = {}      # 路由表
        self.buffer = deque()        # 路由器缓冲区
        self.max_buffer_size = 50    # 最大缓冲区大小
        
    def forward(self, packet):
        """转发数据包到下一跳"""
        if not packet.route:
            logger.error(f"无人机{packet.packet_id}没有路由信息")
            return False
                
        next_hop = packet.route[0]
        if next_hop in self.neighbors:
            link = self.neighbors[next_hop]
            if link.can_accept():
                # 记录离开队列时间
                queue_exit_time = simulation_clock.time()
                if hasattr(packet, 'last_queue_entry_time'):
                    queue_time = queue_exit_time - packet.last_queue_entry_time
                    packet.queue_times.append((packet.last_queue_entry_time, queue_exit_time))
                    packet.total_queue_time += queue_time
                    delattr(packet, 'last_queue_entry_time')
                
                # 记录经过的链路
                packet.record_link_transit(link)

                logger.info(f"路由器{self.node_id}将无人机{packet.packet_id}转发到{next_hop.node_id}")
                packet.update_location("transit", link.link_id)  # 更新位置为传输中                
                link.add_packet(packet)
                return True
            else:
                # 链路拥堵，放入缓冲区
                if len(self.buffer) < self.max_buffer_size:
                    # 记录进入队列时间
                    if not hasattr(packet, 'last_queue_entry_time'):
                        packet.last_queue_entry_time = simulation_clock.time()
                    packet.update_location("buffer", self.node_id)  # 更新位置为路由器缓冲区
                    self.buffer.append(packet)
                    logger.info(f"路由器{self.node_id}缓存无人机{packet.packet_id}，等待链路可用")
                    return True
                else:
                    logger.warning(f"路由器{self.node_id}缓冲区已满，无法接受无人机{packet.packet_id}")
                    return False
        else:
            logger.error(f"路由表错误：路由器{self.node_id}没有到{next_hop.node_id}的链路")
            return False

            
    def update_routing_table(self, destination, next_hop):
        """更新路由表"""
        self.routing_table[destination] = next_hop
        
    # def process_buffer(self):
    #     """处理缓冲区中的数据包"""
    #     if self.buffer:
    #         packet = self.buffer[0]
    #         if self.forward(packet):
    #             self.buffer.popleft()

    def process_buffer(self):
        """处理缓冲区中的数据包"""
        if not self.buffer:
            return
            
        processed = 0
        buffer_size = len(self.buffer)
        
        # 尝试处理所有包，而不仅是第一个
        for _ in range(buffer_size):
            packet = self.buffer[0]
            if self.forward(packet):
                self.buffer.popleft()
                processed += 1
            else:
                # 如果当前包无法转发，将其移到队尾，尝试处理其他包
                self.buffer.append(self.buffer.popleft())
                # 如果循环了一圈还是没有包被处理，就退出循环
                if processed == 0 and _ >= buffer_size - 1:
                    break
                
    def __str__(self):
        return f"路由器[{self.node_id}]@区域{self.region.region_id}"

class EdgeRouter(Router):
    """边缘路由器类，负责连接区域和骨干网"""
    def __init__(self, node_id, region):
        super().__init__(node_id, region)
        self.virtual_paths = {}       # 虚拟通道字典
        self.booking_tables = {}      # 预订表
        
    def create_virtual_path(self, destination_region, capacity):
        """创建到目标区域的虚拟通道，使用秒级精度时间槽"""
        vp_id = f"VP_{self.region.region_id}_{destination_region.region_id}"
        
        # 用精确浮点除法计算间隔，避免整数取整导致实际放行率超标
        # 例: capacity=8 → interval=7.5s → 每分钟恰好 8 架
        interval_seconds = 60.0 / capacity
        
        self.virtual_paths[destination_region] = {
            'id': vp_id,
            'capacity': capacity,        # 设定的容量 (架/分钟)
            'interval': interval_seconds,  # 精确浮点间隔 (秒)
            'destination': destination_region
        }
        
        # 以绝对秒为键的稀疏预约表，避免跨午夜时发生索引回绕。
        self.booking_tables[destination_region] = {}
        logger.info(f"创建虚拟通道: {vp_id}, 容量: {capacity}/分钟, 间隔: {interval_seconds:.2f}秒")
        
    def book_slot(self, destination_region, time_slot, packet_id, max_scan=None,
                  exact=False, observer=None):
        """为数据包在特定时间槽预订位置，严格按容量限制
        
        使用浮点间隔步进，round 到整数秒写入预订表。
        例: interval=7.5s → 候选 slot 序列: 0, 8, 15, 23, 30, 38, 45, 53, 60, ...
        每 60 秒恰好 8 个 slot，不多不少。

        Args:
            max_scan: 最多向后扫描的候选时隙数；None 表示在24小时预约窗口内扫描。
        """
        if destination_region not in self.booking_tables:
            logger.error(f"目标区域{destination_region.region_id}没有虚拟通道")
            return None

        vp = self.virtual_paths[destination_region]
        interval = vp['interval']  # 浮点间隔 (秒)

        if interval <= 0:
            logger.error(f"虚拟通道间隔无效: {interval}")
            return None

        table = self.booking_tables[destination_region]
        booking_horizon = 24 * 60 * 60

        if exact:
            k = round(time_slot / interval)
            slot = round(k * interval)
            if not math.isclose(slot, time_slot, rel_tol=0.0, abs_tol=1e-6):
                if observer is not None:
                    observer(packet_id, self.node_id, destination_region.region_id, time_slot, 'unaligned')
                return None
            if slot >= time_slot + booking_horizon or table.get(slot) is not None:
                if observer is not None and table.get(slot) is not None:
                    observer(packet_id, self.node_id, destination_region.region_id, slot, 'occupied')
                return None
            table[slot] = packet_id
            return slot

        # 计算不早于 time_slot 的第一个候选 slot 索引 (浮点)
        k = math.ceil(time_slot / interval)
        max_k = math.ceil((time_slot + booking_horizon) / interval)

        scan_count = 0  # 已扫描候选时隙数
        while k <= max_k:
            # 达到 max_scan 上限 → 提前失败，触发绕路
            if max_scan is not None and scan_count >= max_scan:
                logger.debug(
                    f"无人机{packet_id} 在 {self.node_id}→{destination_region.region_id} "
                    f"扫描 {scan_count} 个时隙仍无空位，触发绕路"
                )
                return None
            slot = round(k * interval)  # 对齐到整数秒
            if slot >= time_slot + booking_horizon:
                break
            if table.get(slot) is None:
                table[slot] = packet_id
                formatted_slot = time.strftime("%H时%M分%S秒", time.localtime(slot))
                logger.info(
                    f"无人机{packet_id}预订到区域{destination_region.region_id}"
                    f"的时间槽 {formatted_slot}"
                )
                return slot
            if observer is not None:
                observer(packet_id, self.node_id, destination_region.region_id, slot, 'occupied')
            k += 1
            scan_count += 1

        logger.warning(
            f"无法为无人机{packet_id}预订连续时间槽"
            f"（容量{vp['capacity']}架/分钟已满或超出24小时预约窗口）"
        )
        return None

    def book_multi_hop_slot(self, destination_region, time_slot, packet_id, packet_route, max_scan=None,
                            observer=None):
        """为多跳路径预约连续时隙；中间节点不允许等待。

        Args:
            max_scan: 首跳最多扫描的候选时隙数；None 表示不限制。
        """
        if destination_region == self.region:
            logger.error(f"不能为同一区域预订骨干网时间槽")
            return None
        
        # 从已计算的路由中提取边缘路由器序列
        edge_routers_in_route = []
        for node in packet_route:
            if isinstance(node, EdgeRouter):
                edge_routers_in_route.append(node)
        
        if len(edge_routers_in_route) < 2:
            logger.error(f"路由中边缘路由器数量不足，无法进行多跳预订")
            return None
        
        first_edge = edge_routers_in_route[0]
        first_next = edge_routers_in_route[1]
        if first_next.region not in first_edge.virtual_paths:
            logger.error(
                f"边缘路由器{first_edge.node_id}没有到"
                f"{first_next.region.region_id}的虚拟通道"
            )
            return None

        interval = first_edge.virtual_paths[first_next.region]['interval']
        candidate_time = time_slot
        search_end = time_slot + 24 * 60 * 60
        scanned = 0

        while candidate_time < search_end and (
            max_scan is None or scanned < max_scan
        ):
            first_slot = first_edge.book_slot(
                first_next.region, candidate_time, packet_id, observer=observer
            )
            if first_slot is None or first_slot >= search_end:
                if first_slot is not None:
                    first_edge.booking_tables[first_next.region].pop(first_slot, None)
                return None

            hop_bookings = [{
                'edge_router': first_edge,
                'destination_region': first_next.region,
                'slot': first_slot,
            }]
            current_time = first_slot
            success = True

            for i in range(1, len(edge_routers_in_route) - 1):
                current_edge = edge_routers_in_route[i]
                next_edge = edge_routers_in_route[i + 1]
                if next_edge.region not in current_edge.virtual_paths:
                    logger.error(
                        f"边缘路由器{current_edge.node_id}没有到"
                        f"{next_edge.region.region_id}的虚拟通道"
                    )
                    self._rollback_bookings(hop_bookings, packet_id)
                    return None

                previous_edge = edge_routers_in_route[i - 1]
                expected_slot = current_time + self._get_link_delay(
                    previous_edge, current_edge
                ) * 60
                booked_slot = current_edge.book_slot(
                    next_edge.region, expected_slot, packet_id, exact=True, observer=observer
                )
                if booked_slot is None:
                    success = False
                    break

                hop_bookings.append({
                    'edge_router': current_edge,
                    'destination_region': next_edge.region,
                    'slot': booked_slot,
                })
                current_time = booked_slot

            if success:
                logger.info(
                    f"成功为无人机{packet_id}预订连续多跳路径，共{len(hop_bookings)}跳"
                )
                return hop_bookings

            self._rollback_bookings(hop_bookings, packet_id)
            scanned += 1
            first_k = round(first_slot / interval)
            candidate_time = (first_k + 1) * interval

        return None

    def _calculate_backbone_path_to_region(self, destination_region):
        """计算到目标区域的骨干网路径"""
        if destination_region == self.region:
            return [self]
        
        # 简化的BFS实现
        from collections import deque
        
        # 构建骨干网图 - 只包含有直接链路连接的边缘路由器
        backbone_graph = {}
        
        # 添加所有边缘路由器
        all_edge_routers = [self]
        
        # 通过邻居关系找到其他边缘路由器
        for neighbor in self.neighbors:
            if isinstance(neighbor, EdgeRouter) and neighbor not in all_edge_routers:
                all_edge_routers.append(neighbor)
                
        # 为每个边缘路由器建立邻接列表
        for edge_router in all_edge_routers:
            backbone_graph[edge_router] = []
            for neighbor in edge_router.neighbors:
                if isinstance(neighbor, EdgeRouter):
                    backbone_graph[edge_router].append(neighbor)
        
        # BFS寻找最短路径
        queue = deque([(self, [self])])
        visited = {self}
        
        while queue:
            current_router, path = queue.popleft()
            
            if current_router.region == destination_region:
                return path
            
            for neighbor in backbone_graph.get(current_router, []):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))
        
        logger.error(f"无法找到从{self.node_id}到区域{destination_region.region_id}的骨干网路径")
        return None

    def _get_link_delay(self, current_edge, next_edge):
        """获取两个边缘路由器之间的链路延迟"""
        if next_edge in current_edge.neighbors:
            link = current_edge.neighbors[next_edge]
            return link.delay
        return 2  # 默认延迟

    def _rollback_bookings(self, hop_bookings, packet_id):
        """回滚已经做的预订"""
        for booking in hop_bookings:
            edge_router = booking['edge_router']
            dest_region = booking['destination_region']
            slot = booking['slot']
            
            # 取消预订
            if dest_region in edge_router.booking_tables:
                edge_router.booking_tables[dest_region].pop(slot, None)
                logger.info(f"回滚无人机{packet_id}在{edge_router.node_id}的时间槽{slot}")

    def get_all_backbone_paths(self, dest_edge):
        """DFS 枚举从 self 到 dest_edge 的所有简单骨干路径（按跳数升序）。

        只遍历 EdgeRouter 类型的邻居，不进入区域内节点。
        """
        all_paths = []

        def dfs(current, path, visited):
            if current == dest_edge:
                all_paths.append(list(path))
                return
            for neighbor in current.neighbors:
                if isinstance(neighbor, EdgeRouter) and neighbor not in visited:
                    visited.add(neighbor)
                    path.append(neighbor)
                    dfs(neighbor, path, visited)
                    path.pop()
                    visited.remove(neighbor)

        dfs(self, [self], {self})
        all_paths.sort(key=len)  # 短路径（直达）优先
        return all_paths

    def forward(self, packet):
        """重写Router的forward方法，支持多跳预订的严格时间槽转发"""
        # 检查是否为区域间数据包
        if packet.destination.region != self.region:
            current_slot = self.get_current_slot()
            
            # 找到下一跳
            next_hop = None
            for i, node in enumerate(packet.route):
                if node != self:  # 跳过自己
                    next_hop = node
                    packet.route = packet.route[i:]
                    break

            if next_hop and next_hop in self.neighbors:
                link = self.neighbors[next_hop]

                # 情况1：检查多跳预订（优先处理）
                if hasattr(packet, 'hop_bookings') and packet.hop_bookings:
                    # 找到当前跳的预订信息
                    current_booking = None
                    for booking in packet.hop_bookings:
                        if (booking['edge_router'] == self and 
                            booking['destination_region'] == next_hop.region):
                            current_booking = booking
                            break
                    
                    if current_booking:
                        # 检查预订时间是否已到
                        if current_booking['slot'] > current_slot:
                            # 预订时间未到，放入缓冲区等待
                            if len(self.buffer) < self.max_buffer_size:
                                if not hasattr(packet, 'last_queue_entry_time'):
                                    packet.last_queue_entry_time = simulation_clock.time()
                                packet.update_location("buffer", self.node_id)
                                self.buffer.append(packet)
                                logger.info(f"边缘路由器{self.node_id}缓存无人机{packet.packet_id}，等待多跳预订时间{current_booking['slot']}")
                                return True
                            return False
                        
                        # 预订时间已到，检查链路是否可用
                        elif current_booking['slot'] <= current_slot and link.can_accept():
                            queue_exit_time = simulation_clock.time()
                            if hasattr(packet, 'last_queue_entry_time'):
                                queue_time = queue_exit_time - packet.last_queue_entry_time
                                packet.queue_times.append((packet.last_queue_entry_time, queue_exit_time))
                                packet.total_queue_time += queue_time
                                delattr(packet, 'last_queue_entry_time')
                            
                            packet.record_node_visit(next_hop)
                            packet.record_link_transit(link)

                            logger.info(f"边缘路由器{self.node_id}按多跳预订时间槽{current_booking['slot']}转发无人机{packet.packet_id}到{next_hop.node_id}")
                            packet.update_location("transit", link.link_id)
                            link.add_packet(packet)
                            
                            # 从预订列表中移除已使用的预订
                            packet.hop_bookings.remove(current_booking)
                            return True
                        
                        # 预订时间已到但链路满，重新放回缓冲区
                        else:
                            if len(self.buffer) < self.max_buffer_size:
                                if not hasattr(packet, 'last_queue_entry_time'):
                                    packet.last_queue_entry_time = simulation_clock.time()
                                packet.update_location("buffer", self.node_id)
                                self.buffer.append(packet)
                                logger.warning(f"边缘路由器{self.node_id}预订时间已到但链路满，缓存无人机{packet.packet_id}")
                                return True
                            return False
                    else:
                        # 没有找到对应的多跳预订，检查是否有单跳预订
                        logger.warning(f"边缘路由器{self.node_id}未找到无人机{packet.packet_id}的多跳预订信息")

                # 情况2：单跳预订（向后兼容）
                if packet.booked_slot is not None:
                    # 检查预订时间是否已到
                    if packet.booked_slot > current_slot:
                        # 预订时间未到，放入缓冲区等待
                        if len(self.buffer) < self.max_buffer_size:
                            if not hasattr(packet, 'last_queue_entry_time'):
                                packet.last_queue_entry_time = simulation_clock.time()
                            packet.update_location("buffer", self.node_id)
                            self.buffer.append(packet)
                            logger.info(f"边缘路由器{self.node_id}缓存无人机{packet.packet_id}，等待单跳预订时间{packet.booked_slot}")
                            return True
                        return False
                    
                    # 预订时间已到，检查链路是否可用
                    elif packet.booked_slot <= current_slot and link.can_accept():
                        queue_exit_time = simulation_clock.time()
                        if hasattr(packet, 'last_queue_entry_time'):
                            queue_time = queue_exit_time - packet.last_queue_entry_time
                            packet.queue_times.append((packet.last_queue_entry_time, queue_exit_time))
                            packet.total_queue_time += queue_time
                            delattr(packet, 'last_queue_entry_time')
                        
                        packet.record_node_visit(next_hop)
                        packet.record_link_transit(link)

                        logger.info(f"边缘路由器{self.node_id}按单跳预订时间槽{packet.booked_slot}转发无人机{packet.packet_id}到{next_hop.node_id}")
                        packet.update_location("transit", link.link_id)
                        link.add_packet(packet)
                        return True
                    
                    # 预订时间已到但链路满，重新放回缓冲区
                    else:
                        if len(self.buffer) < self.max_buffer_size:
                            if not hasattr(packet, 'last_queue_entry_time'):
                                packet.last_queue_entry_time = simulation_clock.time()
                            packet.update_location("buffer", self.node_id)
                            self.buffer.append(packet)
                            logger.warning(f"边缘路由器{self.node_id}单跳预订时间已到但链路满，缓存无人机{packet.packet_id}")
                            return True
                        return False

                # 情况3：没有任何预订的区域间数据包
                else:
                    logger.warning(f"边缘路由器{self.node_id}收到无预订的区域间无人机{packet.packet_id}")
                    if len(self.buffer) < self.max_buffer_size:
                        if not hasattr(packet, 'last_queue_entry_time'):
                            packet.last_queue_entry_time = simulation_clock.time()
                        packet.update_location("buffer", self.node_id)
                        self.buffer.append(packet)
                        return True
                    return False
            else:
                logger.error(f"边缘路由器{self.node_id}无法找到到下一跳{next_hop.node_id if next_hop else 'None'}的链路")
                return False

        # 对于区域内数据包，使用基类方法处理
        return super().forward(packet)

    def process_buffer(self):
        """处理缓冲区中的数据包
        
        关键设计：区域间包按"本节点当前跳的预订时隙"来判断是否ready，
        未到时隙的区域间包静默等待（不走super循环），避免每tick重复
        update_location("buffer")导致队列统计虚高。
        区域内包交给基类处理。
        """
        if not self.buffer:
            return

        current_slot = self.get_current_slot()

        intra_buffer  = deque()   # 区域内包 → 基类处理
        inter_ready   = []        # 区域间包，本节点时隙已到 → 立即转发
        inter_waiting = deque()   # 区域间包，时隙未到 → 静默等待

        # 一次遍历完成分类，清空缓冲区
        while self.buffer:
            p = self.buffer.popleft()
            if p.destination.region == self.region:
                intra_buffer.append(p)
            else:
                # 找本节点对应的预订时隙
                my_slot = None
                if hasattr(p, 'hop_bookings') and p.hop_bookings:
                    for booking in p.hop_bookings:
                        if booking['edge_router'] == self:
                            my_slot = booking['slot']
                            break
                if my_slot is None:
                    # 向后兼容：单跳预订或已消费完hop_bookings的包
                    my_slot = p.booked_slot

                if my_slot is not None and my_slot <= current_slot:
                    inter_ready.append(p)
                else:
                    inter_waiting.append(p)

        # 1. 转发时隙已到的区域间包
        #    注意：forward() 失败返回 False → 放回 inter_waiting
        #    forward() 可能"成功返回 True 但实际是 re-buffer"（如 slot到了但链路满）
        #    这种情况下 forward() 会 self.buffer.append(packet)，
        #    所以循环结束后需要把 self.buffer 里残留的包也收回 inter_waiting。
        for packet in inter_ready:
            if not self.forward(packet):
                # 链路暂时满，放回等待队列
                inter_waiting.appendleft(packet)

        # forward() 内部 re-buffer 的包收回（防止被下面的赋值覆盖丢失）
        while self.buffer:
            inter_waiting.append(self.buffer.popleft())

        # 2. 区域内包：通过基类处理
        self.buffer = intra_buffer
        super().process_buffer()

        # 3. 时隙未到的区域间包静默放回缓冲区，不触发额外forward/update_location
        self.buffer.extend(inter_waiting)
        
    def get_current_slot(self):
        """返回绝对秒时间，避免跨午夜时预订时间回绕。"""
        return simulation_clock.time()
        
    def __str__(self):
        return f"边缘路由器[{self.node_id}]@区域{self.region.region_id}"

class EndNode(Node):
    """终端节点类（建筑物）"""
    def __init__(self, node_id, region):
        super().__init__(node_id, region)
        self.queue = deque()    # 等待发送的数据包队列
        self.network = None     # 由 DroneNetwork.create_end_node 设置，供 send_packets 使用
        self.packet_counter = 0
        
    def generate_packet(self, destination, network):
        """生成要发送的数据包"""
        self.packet_counter += 1
        packet_id = f"P{self.node_id}_{int(simulation_clock.time())}_{self.packet_counter}"
        packet = Packet(packet_id, self, destination, simulation_clock.time())

        # # 记录进入队列时间
        # packet.last_queue_entry_time = time.time()
        
        # 找出目的地所在区域
        dest_region = destination.region
        current_region = self.region
        
        # 计算路由
        if dest_region == current_region:
            # 区域内通信
            packet.route = network.calculate_local_route(self, destination)
            self.queue.append(packet)
            logger.info(f"终端{self.node_id}生成区域内无人机{packet_id}前往{destination.node_id}")
        else:
            # 区域间通信，需要预订
            packet.route = network.calculate_inter_region_route(self, destination)
            
            # 获取边缘路由器
            edge_router = self.region.edge_router
            
            # 使用已计算的路由来估算到达边缘路由器的时间
            estimated_travel_time = network.estimate_travel_time_from_route(self, packet.route)
            current_slot = edge_router.get_current_slot()
            target_slot = current_slot + estimated_travel_time * 60  # 转换为秒
            
            # 先尝试最短骨干路径；若绕路预计更早到达，则采用绕路结果。
            packet.booking_attempts += 1  # 记录预定尝试次数
            hop_bookings, booked_route = network.try_book_with_rerouting(
                self, destination, target_slot, packet_id, packet.route
            )
            if hop_bookings:
                # 预订成功，保存预订信息（路由可能已换为绕路）
                packet.route = booked_route
                packet.hop_bookings = hop_bookings
                packet.booked_slot = hop_bookings[0]['slot']  # 第一跳的时间槽
                packet.booking_success_time = simulation_clock.time()  # 记录成功预定时间
                packet.time_to_booking = packet.booking_success_time - packet.creation_time  # 计算预定耗时
                
                # 计算在endnode需要等待的时间（基于秒级时隙）
                # 目标：到达edge_router的时间等于 booked_slot
                target_departure_slot = packet.booked_slot - estimated_travel_time * 60
                if target_departure_slot < 0:
                    target_departure_slot = 0
                delay_seconds = target_departure_slot - current_slot
                
                if delay_seconds > 0:
                    packet.departure_time = simulation_clock.time() + delay_seconds
                    logger.info(
                        f"终端{self.node_id}生成区域间无人机{packet_id}前往区域{dest_region.region_id}的"
                        f"{destination.node_id}，多跳预订成功，将在endnode等待{delay_seconds:.2f}秒后出发"
                    )
                else:
                    packet.departure_time = simulation_clock.time()
                    logger.info(
                        f"终端{self.node_id}生成区域间无人机{packet_id}前往区域{dest_region.region_id}的"
                        f"{destination.node_id}，多跳预订成功，立即出发"
                    )
            else:
                # 预订失败
                packet.hop_bookings = None
                packet.booked_slot = None
                packet.departure_time = packet.creation_time  # 预订失败的无人机立即尝试出发
                # 添加到失败预订列表
                if hasattr(network, 'monitor'):
                    network.monitor.failed_bookings.append(packet)
                logger.info(f"终端{self.node_id}生成区域间无人机{packet_id}前往区域{dest_region.region_id}的{destination.node_id}，多跳预订失败，排队等待")
            
            # 无论成功失败都加入队列
            self.queue.append(packet)
                
    def send_packets(self):
        """发送队列中的数据包，包含预订重试机制"""
        if not self.queue:
            return
        
        # 按创建时间排序（确保FIFO）
        self.queue = deque(sorted(self.queue, key=lambda p: p.creation_time))
        
        # 遍历队列中的所有包（不只是第一个）
        packets_to_remove = []
        
        for packet in list(self.queue):
            # 检查是否为区域间包且需要重试预订
            if packet.destination.region != self.region and packet.booked_slot is None and packet.hop_bookings is None:
                # 尝试重新进行多跳预订
                edge_router = self.region.edge_router
                estimated_travel_time = self.network.estimate_travel_time_from_route(
                    self, packet.route
                )
                current_slot = edge_router.get_current_slot()
                target_slot = current_slot + estimated_travel_time * 60
                
                # 重试时重新比较最短路径与可行绕路的预计到达时间。
                packet.booking_attempts += 1  # 记录重试预定次数
                hop_bookings, booked_route = self.network.try_book_with_rerouting(
                    self, packet.destination, target_slot, packet.packet_id, packet.route
                )

                if hop_bookings:
                    packet.route = booked_route   # 路由可能已换为绕路
                    packet.hop_bookings = hop_bookings
                    packet.booked_slot = hop_bookings[0]['slot']  # 第一跳的时间槽
                    if packet.booking_success_time is None:  # 只在首次成功时记录
                        packet.booking_success_time = simulation_clock.time()  # 记录成功预定时间
                        packet.time_to_booking = packet.booking_success_time - packet.creation_time  # 计算预定耗时
                    
                    # 计算在endnode需要等待的时间（基于秒级时隙）
                    target_departure_slot = packet.booked_slot - estimated_travel_time * 60
                    if target_departure_slot < 0:
                        target_departure_slot = 0
                    delay_seconds = target_departure_slot - current_slot
                    if delay_seconds > 0:
                        packet.departure_time = simulation_clock.time() + delay_seconds
                        logger.info(f"终端{self.node_id}重试成功：无人机{packet.packet_id}多跳预订成功，将等待{delay_seconds:.2f}秒后出发")
                    else:
                        packet.departure_time = simulation_clock.time()
                        logger.info(f"终端{self.node_id}重试成功：无人机{packet.packet_id}多跳预订成功，立即出发")
                else:
                    # 预订仍然失败，继续等待
                    logger.debug(f"终端{self.node_id}重试失败：无人机{packet.packet_id}多跳预订失败，继续等待")
                    continue
            
            # 检查是否到了departure_time（对于预定成功的包，需要等待一段时间）
            current_time = simulation_clock.time()
            if hasattr(packet, 'departure_time') and current_time < packet.departure_time:
                # 还没到出发时间，继续等待
                wait_time = packet.departure_time - current_time
                logger.debug(f"无人机{packet.packet_id}还需等待{wait_time:.2f}秒才能从endnode出发")
                continue
            
            # 尝试发送包（区域内包或已预订的区域间包）
            if not packet.route:
                logger.error(f"无人机{packet.packet_id}没有有效路由")
                packets_to_remove.append(packet)
                continue
                
            next_hop = packet.route[0]
            link = self.neighbors.get(next_hop)
            
            if not link:
                logger.error(f"终端{self.node_id}没有到{next_hop.node_id}的链路")
                packets_to_remove.append(packet)
                continue
                
            if link.can_accept():
                # 成功发送
                packets_to_remove.append(packet)
                
                # # 记录队列时间
                # queue_exit_time = time.time()
                # if hasattr(packet, 'last_queue_entry_time'):
                #     queue_time = queue_exit_time - packet.last_queue_entry_time
                #     packet.queue_times.append((packet.last_queue_entry_time, queue_exit_time))
                #     packet.total_queue_time += queue_time
                #     delattr(packet, 'last_queue_entry_time')

                # 保存初始路由
                if not packet.initial_route_nodes:
                    packet.save_initial_route()

                # 记录访问节点和链路
                packet.record_node_visit(next_hop)
                packet.record_link_transit(link)
                
                packet.update_location("transit", link.link_id)
                link.add_packet(packet)
                logger.info(f"终端{self.node_id}发送无人机{packet.packet_id}到{next_hop.node_id}")
            # 如果链路满，继续在队列中等待
        
        # 移除已发送的包
        for packet in packets_to_remove:
            if packet in self.queue:
                self.queue.remove(packet)
            
    def __str__(self):
        return f"终端[{self.node_id}]@区域{self.region.region_id}"

class Link:
    """链路类（空中走廊）"""
    def __init__(self, link_id, capacity, delay, is_local=False):
        self.link_id = link_id        # 链路ID
        self.capacity = capacity      # 容量（每分钟可通过的数据包数）
        self.delay = delay            # 延迟（分钟）
        self.is_local = is_local
        self.packets_in_transit = []  # 在传输中的数据包
        self._transit_sequence = itertools.count()
        self.current_load = 0         # 当前负载
        
    def can_accept(self):
        """检查是否能接受新的数据包"""
        return self.current_load < self.capacity
        
    def add_packet(self, packet):
        """添加数据包到链路"""
        if self.can_accept():
            # 记录进入链路时间
            flight_entry_time = simulation_clock.time()
            packet.last_flight_entry_time = flight_entry_time
            
            travel_time = self.delay * random.uniform(0.9, 1.1) if self.is_local else self.delay
            arrival_time = simulation_clock.time() + travel_time * 60  # 转换为秒
            heapq.heappush(self.packets_in_transit, (arrival_time, next(self._transit_sequence), packet))
            self.current_load += 1
            return True
        return False
        
    def update(self):
        """更新链路状态，传递已到达的数据包"""
        current_time = simulation_clock.time()
        delivered = []
        
        while self.packets_in_transit and self.packets_in_transit[0][0] <= current_time:
            _, _, packet = heapq.heappop(self.packets_in_transit)
            
            # 记录离开链路时间
            flight_exit_time = current_time
            if hasattr(packet, 'last_flight_entry_time'):
                flight_time = flight_exit_time - packet.last_flight_entry_time
                packet.flight_times.append((packet.last_flight_entry_time, flight_exit_time))
                packet.total_flight_time += flight_time
                delattr(packet, 'last_flight_entry_time')

            # 记录到达下一个节点
            if packet.route:
                next_node = packet.route[0]
                packet.record_node_visit(next_node)
            else:
                # 到达目的地
                packet.record_node_visit(packet.destination)
            
            delivered.append(packet)
            self.current_load -= 1
            
        return delivered
        
    def __str__(self):
        return f"链路[{self.link_id}]: 容量={self.capacity}/分钟, 延迟={self.delay}分钟"

class Region:
    """区域类"""
    def __init__(self, region_id):
        self.region_id = region_id    # 区域ID
        self.end_nodes = []           # 终端节点列表
        self.routers = []             # 路由器列表
        self.edge_router = None       # 边缘路由器
        
    def add_end_node(self, node):
        """添加终端节点"""
        self.end_nodes.append(node)
        
    def add_router(self, router):
        """添加路由器"""
        self.routers.append(router)
        
    def set_edge_router(self, router):
        """设置边缘路由器"""
        self.edge_router = router
        self.routers.append(router)
        
    def __str__(self):
        return f"区域[{self.region_id}]: {len(self.end_nodes)}个终端, {len(self.routers)}个路由器"

class DroneNetwork:
    """无人机网络管理类"""
    def __init__(self):
        self.regions = {}                # 区域字典
        self.all_nodes = {}              # 所有节点字典
        self.all_links = []              # 所有链路列表
        self.virtual_paths = {}          # 虚拟通道字典
        self.booking_observer = None

        # 新增：路由策略配置
        self.routing_policy = 'latency'  # 'latency', 'congestion', 'hybrid', 'booking'
        self.congestion_alpha = 2.0
        self.congestion_beta = 2
        self.hybrid_threshold = 0.7
        # 保留旧参数以兼容调用方；当前BP路由依据预计完成时间选择备选路径。
        self.max_scan_slots = 5
    
    def set_routing_policy(self, policy='latency', alpha=2.0, beta=2, threshold=0.7,
                           max_scan_slots=5):
        """设置路由策略

        Args:
            max_scan_slots: 为兼容旧调用方保留；当前预约绕路不使用固定扫描阈值。
        """
        self.routing_policy = policy
        self.congestion_alpha = alpha
        self.congestion_beta = beta
        self.hybrid_threshold = threshold
        self.max_scan_slots = max_scan_slots
        logger.info(f"路由策略设置为: {policy}")

    def try_book_with_rerouting(self, source, destination, target_slot, packet_id, current_route):
        """预约最短骨干路径，并在绕路能更早到达时选择绕路。"""
        source_edge = source.region.edge_router
        dest_edge   = destination.region.edge_router

        # 主路径按物理飞行延迟最短选择；在相同延迟的全连接网中为直达路径。
        primary = self.dijkstra_latency_optimal(source_edge, dest_edge)
        candidate_paths = [primary]
        for path in source_edge.get_all_backbone_paths(dest_edge):
            if path != primary:
                candidate_paths.append(path)

        best_path = None
        best_completion = float('inf')
        for backbone_path in candidate_paths:
            full_route = self._rebuild_full_route(source, destination, backbone_path)
            bookings = source_edge.book_multi_hop_slot(
                destination.region, target_slot, packet_id, full_route
            )
            if bookings is None:
                continue

            last_edge = next(
                node for node in reversed(backbone_path[:-1])
                if isinstance(node, EdgeRouter)
            )
            completion_slot = bookings[-1]['slot'] + source_edge._get_link_delay(
                last_edge, dest_edge
            ) * 60
            source_edge._rollback_bookings(bookings, packet_id)

            if completion_slot < best_completion:
                best_completion = completion_slot
                best_path = backbone_path

        if best_path is None:
            if self.booking_observer is not None:
                self.booking_observer(packet_id, source_edge.node_id, destination.region.region_id,
                                      target_slot, 'no_feasible_path')
            return None, current_route

        final_route = self._rebuild_full_route(source, destination, best_path)
        final_bookings = source_edge.book_multi_hop_slot(
            destination.region, target_slot, packet_id, final_route, observer=self.booking_observer
        )
        if final_bookings is None:
            return None, current_route

        if self.booking_observer is not None:
            for booking in final_bookings:
                self.booking_observer(packet_id, booking['edge_router'].node_id,
                                      booking['destination_region'].region_id,
                                      booking['slot'], 'committed')

        if best_path != primary:
            logger.info(
                f"[绕路] 无人机{packet_id}: "
                f"{' → '.join(node.node_id for node in primary)} 改为 "
                f"{' → '.join(node.node_id for node in best_path)}，"
                "预计到达更早"
            )
        return final_bookings, final_route

    def _rebuild_full_route(self, source, destination, backbone_path):
        """根据骨干路径重建完整路由列表（不含 source 自身）。"""
        # 找 source 侧本地路由器
        source_router = None
        for router in source.neighbors:
            if (isinstance(router, Router)
                    and router in source.region.routers
                    and not isinstance(router, EdgeRouter)):
                source_router = router
                break

        # 找 destination 侧本地路由器
        dest_router = None
        for router in destination.neighbors:
            if (isinstance(router, Router)
                    and router in destination.region.routers
                    and not isinstance(router, EdgeRouter)):
                dest_router = router
                break

        path = []
        if source_router:
            path.append(source_router)
        path.extend(backbone_path)
        if dest_router:
            path.append(dest_router)
        path.append(destination)
        return path

    def create_region(self, region_id):
        """创建新区域"""
        region = Region(region_id)
        self.regions[region_id] = region
        logger.info(f"创建区域：{region_id}")
        return region
        
    def create_end_node(self, region):
        """在区域中创建终端节点"""
        # 获取区域ID中的数字部分（假设格式为"R1"、"R2"等）
        region_num = region.region_id.replace('R', '')
        
        # 计算当前区域的终端节点数量作为序号
        node_index = len(region.end_nodes) + 1
        
        # 创建格式为"EN{区域号}{节点序号}"的ID，例如"EN11"表示区域1的第1个终端节点
        node_id = f"n{region_num}{node_index}"
        
        node = EndNode(node_id, region)
        node.network = self          # 让 send_packets 能访问网络（用于 try_book_with_rerouting）
        region.add_end_node(node)
        self.all_nodes[node_id] = node
        return node
        
    def create_router(self, region):
        """在区域中创建路由器"""
        # 获取区域ID中的数字部分
        region_num = region.region_id.replace('R', '')
        
        # 计算当前区域的普通路由器数量作为序号
        router_count = len([r for r in region.routers if not isinstance(r, EdgeRouter)])
        node_index = router_count + 1
        
        # 创建格式为"R{区域号}{节点序号}"的ID，例如"R11"表示区域1的第1个路由器
        node_id = f"r{region_num}{node_index}"
        
        router = Router(node_id, region)
        region.add_router(router)
        self.all_nodes[node_id] = router
        return router
        
    def create_edge_router(self, region):
        """在区域中创建边缘路由器"""
        # 获取区域ID中的数字部分
        region_num = region.region_id.replace('R', '')
        
        # 边缘路由器ID格式为"ER{区域号}"，例如"ER1"表示区域1的边缘路由器
        node_id = f"g{region_num}"
        
        router = EdgeRouter(node_id, region)
        region.set_edge_router(router)
        self.all_nodes[node_id] = router
        return router
        
    def create_link(self, node1, node2, capacity, delay, capacity_rev=None):
        """创建两个节点之间的链路（每个方向独立管控容量）
        
        参数:
            node1, node2: 两端节点
            capacity:     node1→node2 方向的容量（架/同时在途）
            delay:        飞行延迟（分钟）
            capacity_rev: node2→node1 方向的容量；若不填则与 capacity 相同
        
        例:
            create_link(g1, g2, 24, 2)         → 双向各 24
            create_link(g1, g2, 24, 2, 12)     → g1→g2: 24, g2→g1: 12
        """
        if capacity_rev is None:
            capacity_rev = capacity
            
        # 确定链路类型
        is_local = node1.region == node2.region
        if is_local:
            link_type = "l"  # Local
        else:
            link_type = "e"  # Backbone
        
        # 正向链路：node1 → node2
        fwd_link_id = f"{link_type}_{node1.node_id}_{node2.node_id}"
        fwd_link = Link(fwd_link_id, capacity, delay, is_local=is_local)
        node1.add_neighbor(node2, fwd_link)
        self.all_links.append(fwd_link)
        
        # 反向链路：node2 → node1
        rev_link_id = f"{link_type}_{node2.node_id}_{node1.node_id}"
        rev_link = Link(rev_link_id, capacity_rev, delay, is_local=is_local)
        node2.add_neighbor(node1, rev_link)
        self.all_links.append(rev_link)
        
        logger.info(f"创建双向链路：{node1.node_id} <-> {node2.node_id}, "
                     f"容量: {node1.node_id}→{node2.node_id}={capacity}, "
                     f"{node2.node_id}→{node1.node_id}={capacity_rev}, "
                     f"延迟: {delay}分钟")
        return fwd_link, rev_link
        
    def create_virtual_path(self, source_region, dest_region, capacity):
        """创建区域间的虚拟通道"""
        if not source_region.edge_router or not dest_region.edge_router:
            logger.error(f"区域{source_region.region_id}或{dest_region.region_id}没有边缘路由器")
            return None
            
        vp_id = f"VP_{source_region.region_id}_{dest_region.region_id}"
        source_region.edge_router.create_virtual_path(dest_region, capacity)
        self.virtual_paths[vp_id] = {
            'source': source_region,
            'destination': dest_region,
            'capacity': capacity
        }
        logger.info(f"创建虚拟通道: {vp_id}, 容量: {capacity}/分钟")
        return vp_id
        
    def calculate_local_route(self, source, destination):
        """计算区域内路由，返回路径上的节点列表"""
        if source.region != destination.region:
            logger.error(f"无法计算区域内路由：源节点{source.node_id}和目标节点{destination.node_id}不在同一区域")
            return []
            
        # 找出源节点和目标节点连接的路由器（每个终端节点在测试网络中仅连接一个路由器）
        source_router = None
        dest_router = None
        
        for router in source.neighbors:
            if isinstance(router, Router) and router in source.region.routers:
                source_router = router
                break
                
        for router in destination.neighbors:
            if isinstance(router, Router) and router in destination.region.routers:
                dest_router = router
                break
        
        if not source_router or not dest_router:
            logger.error(f"无法找到从{source.node_id}到{destination.node_id}的路径：缺少路由器连接")
            return []
        
        # 如果源和目标连接到相同路由器，路径很简单
        if source_router == dest_router:
            return [source_router, destination]

        # 本地路由器之间无直连链路，需经由边缘路由器中转
        edge_router = source.region.edge_router
        if edge_router:
            return [source_router, edge_router, dest_router, destination]

        # 回退（不应发生）
        return [source_router, dest_router, destination]
        
    def calculate_inter_region_route(self, source, destination):
        """计算区域间路由，支持多跳骨干网路径"""
        if source.region == destination.region:
            return self.calculate_local_route(source, destination)
            
        # 找出源和目的地的边缘路由器
        source_edge = source.region.edge_router
        dest_edge = destination.region.edge_router
        
        if not source_edge or not dest_edge:
            logger.error("边缘路由器不存在，无法计算区域间路由")
            return []
            
        # 找出源节点和目标节点实际连接的路由器
        source_router = None
        dest_router = None
        
        for router in source.neighbors:
            if isinstance(router, Router) and router in source.region.routers and not isinstance(router, EdgeRouter):
                source_router = router
                break
                
        for router in destination.neighbors:
            if isinstance(router, Router) and router in destination.region.routers and not isinstance(router, EdgeRouter):
                dest_router = router
                break
        
        # 计算骨干网路径
        backbone_path = self.calculate_backbone_route(source_edge, dest_edge)
        
        # 构建完整路径
        path = []
        if source_router:
            path.append(source_router)
        
        # 添加骨干网路径
        path.extend(backbone_path)
        
        if dest_router:
            path.append(dest_router)
        path.append(destination)
        
        return path

    def dijkstra_latency_optimal(self, source_edge, dest_edge):
        """基于延迟的Dijkstra最短路径"""
        import heapq
        
        if source_edge == dest_edge:
            return [source_edge]
        
        # 收集所有边缘路由器
        all_edge_routers = [r.edge_router for r in self.regions.values() if r.edge_router]
        
        # 初始化
        dist = {router: float('inf') for router in all_edge_routers}
        dist[source_edge] = 0
        parent = {router: None for router in all_edge_routers}
        
        # 🔑 添加计数器避免比较 EdgeRouter 对象
        counter = 0
        pq = [(0, counter, source_edge)]  # (distance, counter, node)
        visited = set()
        
        while pq:
            d_u, _, u = heapq.heappop(pq)  # 忽略 counter
            
            if u in visited:
                continue
            visited.add(u)
            
            if u == dest_edge:
                break
            
            # 遍历邻居
            for v in u.neighbors:
                if not isinstance(v, EdgeRouter) or v not in all_edge_routers:
                    continue
                
                link = u.neighbors[v]
                cost = link.delay
                alt = dist[u] + cost
                
                if alt < dist[v]:
                    dist[v] = alt
                    parent[v] = u
                    counter += 1  # 每次入队递增计数器
                    heapq.heappush(pq, (alt, counter, v))
        
        # 重建路径
        path = []
        current = dest_edge
        while current:
            path.append(current)
            current = parent[current]
        path.reverse()
        
        return path if path[0] == source_edge else [source_edge, dest_edge]

    def dijkstra_congestion_aware(self, source_edge, dest_edge, alpha=2.0, beta=2):
        """拥塞感知Dijkstra"""
        import heapq
        
        if source_edge == dest_edge:
            return [source_edge]
        
        all_edge_routers = [r.edge_router for r in self.regions.values() if r.edge_router]
        
        dist = {router: float('inf') for router in all_edge_routers}
        dist[source_edge] = 0
        parent = {router: None for router in all_edge_routers}
        
        # 🔑 添加计数器避免比较 EdgeRouter 对象
        counter = 0
        pq = [(0, counter, source_edge)]
        visited = set()
        
        while pq:
            d_u, _, u = heapq.heappop(pq)  # 忽略 counter
            
            if u in visited:
                continue
            visited.add(u)
            
            if u == dest_edge:
                break
            
            for v in u.neighbors:
                if not isinstance(v, EdgeRouter) or v not in all_edge_routers:
                    continue
                
                link = u.neighbors[v]
                
                # 计算拥塞惩罚
                utilization = link.current_load / link.capacity if link.capacity > 0 else 0
                congestion_penalty = 1 + alpha * (utilization ** beta)
                cost = link.delay * congestion_penalty
                
                alt = dist[u] + cost
                
                if alt < dist[v]:
                    dist[v] = alt
                    parent[v] = u
                    counter += 1  # 每次入队递增计数器
                    heapq.heappush(pq, (alt, counter, v))
        
        # 重建路径
        path = []
        current = dest_edge
        while current:
            path.append(current)
            current = parent[current]
        path.reverse()
        
        return path if path[0] == source_edge else [source_edge, dest_edge]

    def dijkstra_booking_aware(self, source_edge, dest_edge, alpha=4.0, beta=2, lookahead=300):
        """基于预订表占用率的Dijkstra路由 ── BP独有优势。

        代价函数：每条骨干边的代价 = link.delay × (1 + alpha × util^beta)
        其中 util = 未来 lookahead 秒内该虚拟通道的预订占用率 [0, 1]。

        与 dijkstra_congestion_aware 的区别：
          congestion  → 使用 link.current_load（当前在途数，滞后指标）
          booking     → 使用 booking_table 占用率（未来负载，超前指标）

        参数:
            alpha:     拥塞惩罚系数（越大越倾向于绕路）
            beta:      惩罚曲线指数（越大在高占用时惩罚越陡）
            lookahead: 统计预订表的未来时间窗口（秒，默认5分钟）
        """
        import heapq, math

        if source_edge == dest_edge:
            return [source_edge]

        all_edge_routers = [r.edge_router for r in self.regions.values() if r.edge_router]
        current_slot = source_edge.get_current_slot()

        def booking_utilization(edge_router, dest_region):
            """计算 edge_router→dest_region 虚拟通道在 lookahead 窗口内的预订占用率。"""
            if dest_region not in edge_router.virtual_paths:
                return 0.0
            if dest_region not in edge_router.booking_tables:
                return 0.0
            vp = edge_router.virtual_paths[dest_region]
            interval = vp['interval']  # 浮点秒数
            table = edge_router.booking_tables[dest_region]
            start = current_slot
            end = current_slot + lookahead

            total_slots = 0
            booked_slots = 0
            k = math.ceil(start / interval)
            while True:
                slot = round(k * interval)
                if slot >= end:
                    break
                total_slots += 1
                if table.get(slot) is not None:
                    booked_slots += 1
                k += 1

            return booked_slots / total_slots if total_slots > 0 else 0.0

        dist = {router: float('inf') for router in all_edge_routers}
        dist[source_edge] = 0
        parent = {router: None for router in all_edge_routers}

        counter = 0
        pq = [(0, counter, source_edge)]
        visited = set()

        while pq:
            d_u, _, u = heapq.heappop(pq)
            if u in visited:
                continue
            visited.add(u)
            if u == dest_edge:
                break

            for v in u.neighbors:
                if not isinstance(v, EdgeRouter) or v not in all_edge_routers:
                    continue

                link = u.neighbors[v]

                # 用预订占用率计算拥塞惩罚
                util = booking_utilization(u, v.region)
                congestion_penalty = 1 + alpha * (util ** beta)
                cost = link.delay * congestion_penalty

                alt = dist[u] + cost
                if alt < dist[v]:
                    dist[v] = alt
                    parent[v] = u
                    counter += 1
                    heapq.heappush(pq, (alt, counter, v))

        path = []
        current = dest_edge
        while current:
            path.append(current)
            current = parent[current]
        path.reverse()

        logger.info(
            f"[booking路由] {source_edge.node_id}→{dest_edge.node_id}: "
            + " → ".join(r.node_id for r in path)
        )
        return path if path[0] == source_edge else [source_edge, dest_edge]

    def calculate_backbone_route_bfs(self, source_edge, dest_edge):
        """使用BFS计算骨干网中边缘路由器之间的路由（原始方法，向后兼容）"""
        if source_edge == dest_edge:
            return [source_edge]
        
        from collections import deque
        
        # 构建骨干网图 - 更直接的方法
        backbone_graph = {}
        
        # 初始化所有边缘路由器
        all_edge_routers = []
        for region in self.regions.values():
            if region.edge_router:
                all_edge_routers.append(region.edge_router)
                backbone_graph[region.edge_router] = []
        
        # 直接从每个边缘路由器的邻居中找其他边缘路由器
        for edge_router in all_edge_routers:
            for neighbor in edge_router.neighbors:
                if isinstance(neighbor, EdgeRouter) and neighbor in all_edge_routers:
                    backbone_graph[edge_router].append(neighbor)
        
        # 调试输出
        logger.info("骨干网拓扑:")
        for router, neighbors in backbone_graph.items():
            neighbor_ids = [n.node_id for n in neighbors]
            logger.info(f"  {router.node_id} -> {neighbor_ids}")
        
        # BFS寻找最短路径
        queue = deque([(source_edge, [source_edge])])
        visited = {source_edge}
        
        while queue:
            current_router, path = queue.popleft()
            
            if current_router == dest_edge:
                logger.info(f"找到骨干网路径: {' -> '.join([r.node_id for r in path])}")
                return path
            
            for neighbor in backbone_graph.get(current_router, []):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))
        
        logger.error(f"无法找到从{source_edge.node_id}到{dest_edge.node_id}的骨干网路径")
        return [source_edge, dest_edge]  # 回退方案
    def calculate_backbone_route_hybrid(self, source_edge, dest_edge, threshold=0.7, alpha=2.0, beta=2):
        """混合路由策略"""
        # 计算全局平均利用率
        total_util = 0
        count = 0
        for link in self.all_links:
            # 只统计骨干链路
            is_backbone = False
            for node in self.all_nodes.values():
                for neighbor, neighbor_link in node.neighbors.items():
                    if neighbor_link == link and node.region != neighbor.region:
                        is_backbone = True
                        break
                if is_backbone:
                    break
            
            if is_backbone and link.capacity > 0:
                total_util += link.current_load / link.capacity
                count += 1
        
        avg_util = total_util / count if count > 0 else 0
        
        logger.info(f"全局骨干网平均利用率: {avg_util:.2f}, 阈值: {threshold}")
        
        # 根据负载选择策略
        if avg_util < threshold:
            logger.info("选择延迟优化路由")
            return self.dijkstra_latency_optimal(source_edge, dest_edge)
        else:
            logger.info("选择拥塞感知路由")
            return self.dijkstra_congestion_aware(source_edge, dest_edge, alpha, beta)

    def calculate_backbone_route(self, source_edge, dest_edge):
        """统一的骨干网路由接口，根据策略调用不同算法
        
        策略说明:
            'bfs'       - BFS最少跳数（向后兼容）
            'latency'   - Dijkstra最短延迟
            'congestion'- Dijkstra拥塞感知（基于实时在途数）
            'hybrid'    - 低负载用latency，高负载用congestion
            'booking'   - Dijkstra预订感知（基于预订表占用率，BP独有）
        """
        if self.routing_policy == 'bfs':
            return self.calculate_backbone_route_bfs(source_edge, dest_edge)
        elif self.routing_policy == 'latency':
            return self.dijkstra_latency_optimal(source_edge, dest_edge)
        elif self.routing_policy == 'congestion':
            return self.dijkstra_congestion_aware(source_edge, dest_edge,
                                                self.congestion_alpha, self.congestion_beta)
        elif self.routing_policy == 'hybrid':
            return self.calculate_backbone_route_hybrid(source_edge, dest_edge,
                                                        self.hybrid_threshold,
                                                        self.congestion_alpha,
                                                        self.congestion_beta)
        elif self.routing_policy == 'booking':
            return self.dijkstra_booking_aware(source_edge, dest_edge,
                                               self.congestion_alpha, self.congestion_beta)
        else:
            logger.warning(f"未知路由策略 '{self.routing_policy}'，使用默认BFS")
            return self.calculate_backbone_route_bfs(source_edge, dest_edge)
    def estimate_travel_time_from_route(self, source, packet_route):
        """基于已计算的路由估算从源节点到第一个边缘路由器的旅行时间（分钟）"""
        
        if not packet_route:
            logger.warning(f"无路由信息，使用默认估算时间")
            return random.uniform(1, 3)
        
        # 构建完整的节点路径（包括源节点）
        full_path = [source] + packet_route
        
        # 找到第一个边缘路由器在路径中的位置
        first_edge_router_index = None
        for i, node in enumerate(full_path):
            if isinstance(node, EdgeRouter):
                first_edge_router_index = i
                break
        
        if first_edge_router_index is None:
            logger.warning(f"路由中未找到边缘路由器，使用默认估算时间")
            return random.uniform(1, 3)
        
        # 计算到第一个边缘路由器的完整路径延迟（包括从源节点开始的所有跳段）
        total_delay = 0
        path_to_edge_router = full_path[:first_edge_router_index + 1]
        
        # 从源节点开始，计算每一跳的延迟
        for i in range(len(path_to_edge_router) - 1):
            current_node = path_to_edge_router[i]
            next_node = path_to_edge_router[i + 1]
            
            # 查找连接这两个节点的链路
            if next_node in current_node.neighbors:
                link = current_node.neighbors[next_node]
                total_delay += link.delay
                logger.debug(f"跳段 {current_node.node_id} -> {next_node.node_id}: 延迟 {link.delay} 分钟")
            else:
                # 如果找不到直接链路，使用默认延迟
                logger.warning(f"无法找到从{current_node.node_id}到{next_node.node_id}的直接链路")
                total_delay += 1  # 默认1分钟延迟
        
        # 添加噪声：延迟的±20%随机变化
        noise_factor = random.uniform(1.0, 1.0)

         # 添加噪声：延迟的±40%随机变化
        # noise_factor = random.uniform(0.6, 1.4)
        
        # # 0噪声
        # noise_factor = 1.0


        estimated_time = total_delay * noise_factor
        
        # 确保估计时间至少为0.1分钟
        estimated_time = max(0.1, estimated_time)
        
        edge_router_id = path_to_edge_router[-1].node_id if path_to_edge_router else "未知"
        logger.debug(f"基于路由估算从{source.node_id}到边缘路由器{edge_router_id}的旅行时间: {estimated_time:.2f}分钟 (基础延迟: {total_delay}分钟, 包含{len(path_to_edge_router)-1}跳)")
        
        return estimated_time
        
    def update_network(self):
        """更新网络状态"""
        # 处理所有链路上传输的数据包
        for link in self.all_links:
            delivered_packets = link.update()
            for packet in delivered_packets:

                next_hop = packet.route[0]
                packet.route.pop(0)  # 移除已经走过的路由点
                
                if not packet.route:
                    logger.info(f"无人机{packet.packet_id}到达目的地点{next_hop.node_id}")
                    packet.update_location("arrived", next_hop.node_id)  # 更新位置为arrived
                    # 记录到达时间
                    packet.arrival_time = simulation_clock.time()
                else:
                    if isinstance(next_hop, Router):
                        next_hop.forward(packet)

                    
        # 2) 随机顺序处理所有路由器（含 EdgeRouter）的缓冲区
        routers = [n for n in self.all_nodes.values() if isinstance(n, Router)]
        random.shuffle(routers)
        for router in routers:
            router.process_buffer()

                
        # 3) 随机顺序调用各 EndNode.send_packets()，避免固定偏置
        endnodes = [n for n in self.all_nodes.values() if isinstance(n, EndNode)]
        random.shuffle(endnodes)
        for endnode in endnodes:
            endnode.send_packets()

def save_monitor_json(monitor, filename='monitor.json'):
    """使用JSON格式保存监控数据完整版"""
    import json
    from datetime import datetime
    
    try:
        # 创建可序列化的数据结构
        data = {
            'metadata': {
                'simulation_time': datetime.now().isoformat(),
                'total_duration': monitor.timestamps[-1] - monitor.timestamps[0] if monitor.timestamps else 0,
                'total_time_points': len(monitor.timestamps),
                'total_packets': len(monitor.all_packets),
                'failed_bookings': len(monitor.failed_bookings) if hasattr(monitor, 'failed_bookings') else 0
            },
            'timestamps': monitor.timestamps,
            'link_loads': {k: v for k, v in monitor.link_loads.items()},
            'node_queues': {k: v for k, v in monitor.node_queues.items()},
            'endpoint_flow_queues': {
                source_region_id: {
                    destination_region_id: queue_lengths
                    for destination_region_id, queue_lengths in destination_queues.items()
                }
                for source_region_id, destination_queues in
                getattr(monitor, 'endpoint_flow_queues', {}).items()
            },
            'router_buffers': {k: v for k, v in monitor.router_buffers.items()},
            
            # per-link 队列数据
            'edge_router_link_buffers': {k: v for k, v in monitor.edge_router_link_buffers.items()} if hasattr(monitor, 'edge_router_link_buffers') else {},
            
            # 新增：无人机生成数据
            'generation_data': {
                'demand_pattern': getattr(monitor, 'demand_pattern', 'unknown'),
                'peak_rate': getattr(monitor, 'peak_rate', None),
                'base_rate': getattr(monitor, 'base_rate', None),
                'generation_times': getattr(monitor, 'generation_times', []),
                'generation_rates': getattr(monitor, 'generation_rates', []),
                'generation_stats': getattr(monitor, 'generation_stats', None)
            },
            'packets': [],
            'network_structure': {}
        }
        
        # 保存无人机数据
        for packet in monitor.all_packets:
            packet_data = {
                'packet_id': packet.packet_id,
                'creation_time': packet.creation_time,
                'arrival_time': packet.arrival_time,
                'total_queue_time': packet.total_queue_time,
                'total_flight_time': packet.total_flight_time,
                'current_location_type': packet.current_location_type,
                'current_container_id': packet.current_container_id,
                
                # 节点和区域信息
                'source_id': packet.source.node_id if hasattr(packet, 'source') and packet.source else None,
                'destination_id': packet.destination.node_id if hasattr(packet, 'destination') and packet.destination else None,
                'source_region_id': packet.source_region.region_id if hasattr(packet, 'source_region') and packet.source_region else None,
                'destination_region_id': packet.destination_region.region_id if hasattr(packet, 'destination_region') and packet.destination_region else None,
                
                # 路径信息
                'initial_route_node_ids': [node.node_id for node in packet.initial_route_nodes] if hasattr(packet, 'initial_route_nodes') and packet.initial_route_nodes else [],
                'actual_path_node_ids': [node.node_id for node in packet.actual_path_nodes] if hasattr(packet, 'actual_path_nodes') and packet.actual_path_nodes else [],
                
                # 时间记录
                'queue_times': getattr(packet, 'queue_times', []),
                'flight_times': getattr(packet, 'flight_times', []),
                'location_history': getattr(packet, 'location_history', []),
                
                # 预订信息
                'booked_slot': getattr(packet, 'booked_slot', None),
                'hop_bookings_count': len(packet.hop_bookings) if hasattr(packet, 'hop_bookings') and packet.hop_bookings else 0,
                
                # 计算派生属性
                'is_inter_region': packet.source_region.region_id != packet.destination_region.region_id,
                'is_completed': packet.arrival_time is not None,
                'total_journey_time': (packet.arrival_time - packet.creation_time) if packet.arrival_time else None,
                'planned_hops': len(packet.initial_route_nodes) - 1 if hasattr(packet, 'initial_route_nodes') and packet.initial_route_nodes else 0,
                'actual_hops': len(packet.actual_path_nodes) - 1 if hasattr(packet, 'actual_path_nodes') and packet.actual_path_nodes else 0
            }
            data['packets'].append(packet_data)
        
        # 保存网络结构信息
        if hasattr(monitor, 'network') and monitor.network:
            network_structure = {
                'regions': {},
                'nodes': {},
                'links': [],
                'virtual_paths': {}
            }
            
            # 区域信息
            for region_id, region in monitor.network.regions.items():
                network_structure['regions'][region_id] = {
                    'end_node_ids': [node.node_id for node in region.end_nodes],
                    'router_ids': [router.node_id for router in region.routers if not isinstance(router, EdgeRouter)],
                    'edge_router_id': region.edge_router.node_id if region.edge_router else None,
                    'end_node_count': len(region.end_nodes),
                    'router_count': len([router for router in region.routers if not isinstance(router, EdgeRouter)])
                }
            
            # 节点信息
            for node_id, node in monitor.network.all_nodes.items():
                network_structure['nodes'][node_id] = {
                    'type': type(node).__name__,
                    'region_id': node.region.region_id,
                    'neighbor_ids': [neighbor.node_id for neighbor in node.neighbors.keys()] if hasattr(node, 'neighbors') else []
                }
            
            # 链路信息
            for link in monitor.network.all_links:
                connected_nodes = []
                link_type = 'local'  # 默认为本地链路
                
                for node in monitor.network.all_nodes.values():
                    for neighbor, neighbor_link in node.neighbors.items():
                        if neighbor_link == link:
                            connected_nodes.append(node.node_id)
                            # 判断链路类型
                            if node.region.region_id != neighbor.region.region_id:
                                link_type = 'backbone'
                            break
                
                network_structure['links'].append({
                    'link_id': link.link_id,
                    'capacity': link.capacity,
                    'delay': link.delay,
                    'connected_nodes': list(set(connected_nodes)),
                    'link_type': link_type
                })
            
            # 虚拟通道信息
            for vp_id, vp_info in monitor.network.virtual_paths.items():
                network_structure['virtual_paths'][vp_id] = {
                    'source_region': vp_info['source'].region_id,
                    'destination_region': vp_info['destination'].region_id,
                    'capacity': vp_info['capacity']
                }
            
            data['network_structure'] = network_structure
        
        # 保存为JSON文件
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"监控数据已成功保存为JSON文件: {filename}")
        logger.info(f"保存内容:")
        logger.info(f"  - {len(data['packets'])} 架无人机")
        logger.info(f"  - {len(data['timestamps'])} 个时间点")
        logger.info(f"  - 生成模式: {data['generation_data']['demand_pattern']}")
        if data['generation_data']['generation_stats']:
            logger.info(f"  - 生成窗口数: {len(data['generation_data']['generation_stats']['actual_counts'])}")
        
        return data
        
    except Exception as e:
        logger.error(f"保存JSON失败: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise

def load_monitor_json(filename='monitor.json'):
    """从JSON文件加载监控数据"""
    import json
    
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        logger.info(f"成功从JSON文件加载数据: {filename}")
        logger.info(f"数据包含:")
        logger.info(f"  - {len(data.get('packets', []))} 架无人机")
        logger.info(f"  - {len(data.get('timestamps', []))} 个时间点")
        logger.info(f"  - 模拟时长: {data.get('metadata', {}).get('total_duration', 0):.1f} 秒")
        
        return data
        
    except Exception as e:
        logger.error(f"加载JSON失败: {e}")
        return None

def load_monitor(filename='monitor.pkl'):
    """从文件加载监控数据"""
    import pickle
    try:
        with open(filename, 'rb') as f:
            data = pickle.load(f)
        logger.info(f"监控数据已从 {filename} 加载")
        return data
    except Exception as e:
        logger.error(f"加载监控数据失败: {e}")
        return None

# 如果你需要重建完整的Monitor对象，可以添加这个函数
def rebuild_monitor_from_data(data, network=None):
    """从保存的数据重建NetworkMonitor对象"""
    monitor = NetworkMonitor(network)
    
    # 恢复基本数据
    monitor.timestamps = data['timestamps']
    monitor.link_loads = defaultdict(list, data['link_loads'])
    monitor.node_queues = defaultdict(list, data['node_queues'])
    monitor.endpoint_flow_queues = {
        source_region_id: {
            destination_region_id: list(queue_lengths)
            for destination_region_id, queue_lengths in destination_queues.items()
        }
        for source_region_id, destination_queues in
        data.get('endpoint_flow_queues', {}).items()
    }
    monitor.router_buffers = defaultdict(list, data['router_buffers'])
    
    # 创建简化的packet对象（只包含统计数据，不包含复杂引用）
    class SimplePacket:
        def __init__(self, data):
            for key, value in data.items():
                setattr(self, key, value)
    
    monitor.all_packets = [SimplePacket(pkt_data) for pkt_data in data['packets_data']]
    monitor.packet_ids = {pkt.packet_id for pkt in monitor.all_packets}
    
    return monitor
def load_monitor(filename='monitor.pkl'):
    """从文件加载 NetworkMonitor 对象"""
    import pickle
    try:
        with open(filename, 'rb') as f:
            monitor = pickle.load(f)
        logger.info(f"Monitor 已从 {filename} 加载")
        return monitor
    except Exception as e:
        logger.error(f"加载 Monitor 失败: {e}")
        return None


# 测试代码
def create_test_network(region_count=5):
    """创建线性连接的区域测试网络，默认保持五区域拓扑。"""
    if region_count < 2:
        raise ValueError("At least two regions are required")
    network = DroneNetwork()

    regions = [network.create_region(f"R{i}") for i in range(1, region_count + 1)]
    edge_routers = []

    for region in regions:
        for _ in range(2):
            network.create_end_node(region)
            network.create_router(region)
        edge_routers.append(network.create_edge_router(region))

    # 创建区域内链路（完全平衡）
    for region in regions:
        local_routers = [r for r in region.routers if not isinstance(r, EdgeRouter)]
        end_nodes = region.end_nodes  # 2 个终端节点

        # 一对一绑定：end_nodes[i] → local_routers[i]
        for i, end_node in enumerate(end_nodes):
            network.create_link(end_node, local_routers[i], 200, 0.5)

        # 每个本地路由器连接到边缘路由器（不建本地路由器之间的直连）
        for local_router in local_routers:
            network.create_link(local_router, region.edge_router, 200, 0.5)

    # 只连接相邻区域；骨干容量、飞行延迟和双向虚拟路径容量保持不变。
    for edge_a, edge_b in zip(edge_routers, edge_routers[1:]):
        network.create_link(edge_a, edge_b, 16, 2, capacity_rev=16)
        network.create_virtual_path(edge_a.region, edge_b.region, 8)
        network.create_virtual_path(edge_b.region, edge_a.region, 8)

    logger.info("测试网络创建完成（%s区域，链式骨干网）", region_count)
    return network

def plot_drone_network(network):
    """绘制五个区域边缘路由器组成的链式骨干网拓扑。"""

    custom_node_positions = {}
    # 创建一个新的图
    G = nx.Graph()
    
    # 为不同类型的节点定义不同颜色
    node_colors = {
        'EndNode': 'skyblue',
        'Router': 'lightgreen', 
        'EdgeRouter': 'salmon'
    }
    
    region_ids = list(network.regions)
    region_count = len(region_ids)
    region_spacing = 12
    region_positions = {
        region_id: ((index - (region_count - 1) / 2) * region_spacing, 0.0)
        for index, region_id in enumerate(region_ids)
    }
    
    # 初始化custom_node_positions为空字典（如果为None）
    if custom_node_positions is None:
        custom_node_positions = {}
    
    # 存储节点和位置映射
    node_positions = {}
    node_colors_dict = {}
    node_shapes = {}
    node_sizes = {}
    node_labels = {}
    
    # 添加所有节点到图
    for region_id, region in network.regions.items():
        base_x, base_y = region_positions[region_id]
        
        # ===== 保持原有的相对位置参数 =====
        endnode_angle_offset = 160  # 将160度转换为弧度
        router_angle_offset = np.pi/2
        endnode_radius = 3
        router_radius = 1.5
        # ================================
        
        # 添加终端节点（围绕区域中心分布）
        for idx, node in enumerate(region.end_nodes):
            G.add_node(node)
            # 检查是否有自定义位置，否则使用计算位置
            if node.node_id in custom_node_positions:
                x, y = custom_node_positions[node.node_id]
            else:
                angle = endnode_angle_offset + 2 * np.pi * idx / len(region.end_nodes)
                x = base_x + endnode_radius * np.cos(angle)
                y = base_y + endnode_radius * np.sin(angle)
            
            node_positions[node] = (x, y)
            node_colors_dict[node] = node_colors['EndNode']
            node_shapes[node] = 'o'
            node_sizes[node] = 1000
            node_labels[node] = node.node_id
        
        # 添加普通路由器（围绕中心较近处分布）
        routers = [r for r in region.routers if not isinstance(r, EdgeRouter)]
        for idx, node in enumerate(routers):
            G.add_node(node)
            # 检查是否有自定义位置，否则使用计算位置
            if node.node_id in custom_node_positions:
                x, y = custom_node_positions[node.node_id]
            else:
                angle = router_angle_offset + 2 * np.pi * idx / max(len(routers), 1) if routers else 0
                x = base_x + router_radius * np.cos(angle)
                y = base_y + router_radius * np.sin(angle)
            
            node_positions[node] = (x, y)
            node_colors_dict[node] = node_colors['Router']
            node_shapes[node] = '^'
            node_sizes[node] = 1150
            node_labels[node] = node.node_id
        
        # 添加边缘路由器（位于区域中心）
        if region.edge_router:
            node = region.edge_router
            G.add_node(node)
            # 检查是否有自定义位置，否则使用区域中心
            if node.node_id in custom_node_positions:
                x, y = custom_node_positions[node.node_id]
            else:
                x, y = base_x, base_y
                
            node_positions[node] = (x, y)
            node_colors_dict[node] = node_colors['EdgeRouter']
            node_shapes[node] = 's'
            node_sizes[node] = 1200
            node_labels[node] = node.node_id
    
    # 添加所有链路
    for link in network.all_links:
        # 寻找这个链路连接的节点
        for node in G.nodes():
            for neighbor in node.neighbors:
                if node.neighbors[neighbor] == link and neighbor in G.nodes():
                    # 判断链路类型
                    if node.region == neighbor.region:
                        # 区域内链路
                        G.add_edge(node, neighbor, color='black', weight=1)
                    else:
                        # 骨干网链路
                        G.add_edge(node, neighbor, color='red', weight=3)
                    break
    
    # 获取边颜色和宽度
    edge_colors = []
    edge_widths = []
    
    for u, v in G.edges():
        if u.region == v.region:
            edge_colors.append('black')
            edge_widths.append(1)
        else:
            edge_colors.append('red')
            edge_widths.append(3)
    
    plt.figure(figsize=(13, 13))
    
    # 绘制边
    nx.draw_networkx_edges(G, node_positions, width=edge_widths, edge_color=edge_colors, alpha=0.7)
    
    # 绘制不同形状的节点（使用matplotlib直接绘制，而不是networkx）
    for node_type, shape in [
        (EndNode, 'o'),  # 终端节点用圆形
        (EdgeRouter, 's'),  # 边缘路由器用正方形
        (Router, '^')   # 普通路由器用三角形
    ]:
        # 筛选此类型的节点（对于Router排除EdgeRouter）
        if node_type == Router:
            nodes = [n for n in G.nodes() if isinstance(n, Router) and not isinstance(n, EdgeRouter)]
        else:
            nodes = [n for n in G.nodes() if isinstance(n, node_type)]
        
        if not nodes:
            continue
            
        # 获取这些节点的位置、颜色和大小
        pos_x = [node_positions[n][0] for n in nodes]
        pos_y = [node_positions[n][1] for n in nodes]
        colors = [node_colors_dict[n] for n in nodes]
        sizes = [node_sizes[n] for n in nodes]
        
        # 绘制此类型节点
        plt.scatter(pos_x, pos_y, c=colors, s=sizes, marker=shape, 
                    edgecolor='black', linewidth=1, alpha=0.8)
    
    # 绘制标签
    label_pos = {k: (v[0], v[1]) for k, v in node_positions.items()}  # 复制位置，避免修改原始值
    nx.draw_networkx_labels(G, label_pos, labels=node_labels, font_size=14)
    
    # 添加图例
    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=node_colors['EndNode'], 
                  markersize=10, label='End Node'),
        plt.Line2D([0], [0], marker='^', color='w', markerfacecolor=node_colors['Router'], 
                  markersize=10, label='Router'),
        plt.Line2D([0], [0], marker='s', color='w', markerfacecolor=node_colors['EdgeRouter'], 
                  markersize=10, label='Edge Router'),
        plt.Line2D([0], [0], color='black', linewidth=1, label='Local Link'),
        plt.Line2D([0], [0], color='red', linewidth=3, label='Backbone Link')
    ]
    
    plt.legend(handles=legend_elements, loc='upper right', fontsize=15)
    plt.title(f'Drone Network Topology ({region_count}-region chain backbone)', fontsize=16)
    plt.axis('equal')
    plt.axis('off')
    plt.tight_layout()
    
    # 保存并显示图
    plt.savefig('drone_network_topology.png', dpi=300)
    plt.show()
def get_bimodal_generation_rate(current_time, total_duration, peak_rate=0.8, base_rate=0.05):
    """
    计算双峰需求模式下的无人机生成概率
    
    Args:
        current_time: 当前仿真时间(秒)
        total_duration: 总仿真时长(秒)
        peak_rate: 高峰期生成概率 (0-1)
        base_rate: 低谷期生成概率 (0-1)
    
    Returns:
        当前时刻的生成概率
    """
    # 将时间归一化到 [0, 1]
    normalized_time = current_time / total_duration
    
    # 双峰分布：在 25% 和 75% 处有两个高峰
    # 使用高斯分布叠加
    peak1_center = 0.25  # 第一个高峰在 25% 时间点
    peak2_center = 0.75  # 第二个高峰在 75% 时间点
    peak_width = 0.08    # 高峰宽度
    
    # 计算两个高斯峰的贡献
    peak1_contribution = np.exp(-((normalized_time - peak1_center) ** 2) / (2 * peak_width ** 2))
    peak2_contribution = np.exp(-((normalized_time - peak2_center) ** 2) / (2 * peak_width ** 2))
    
    # 合并两个峰值
    peak_factor = max(peak1_contribution, peak2_contribution)
    
    # 计算最终生成率：基础率 + 峰值增量
    generation_rate = base_rate + (peak_rate - base_rate) * peak_factor
    
    return generation_rate


def plot_generation_rate_curve(monitor, demand_pattern):
    """绘制无人机生成率曲线，并保存数据到monitor"""
    plt.rcParams.update({'font.size': 16})
    
    if not hasattr(monitor, 'generation_rates') or not monitor.generation_rates:
        logger.warning("没有生成率数据")
        return None
    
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
    
    # 计算窗口统计数据
    generation_stats = None
    
    if monitor.all_packets:
        window_size = 30  # 30秒窗口
        time_bins = np.arange(0, max(monitor.generation_times) + window_size, window_size)
        actual_counts = []
        
        # 获取仿真开始时间
        if len(monitor.all_packets) > 0:
            first_packet_time = min(p.creation_time for p in monitor.all_packets)
            simulation_start_time = first_packet_time - monitor.timestamps[0]
        else:
            simulation_start_time = 0
        
        for i in range(len(time_bins) - 1):
            count = 0
            for packet in monitor.all_packets:
                relative_time = packet.creation_time - simulation_start_time
                if time_bins[i] <= relative_time < time_bins[i+1]:
                    count += 1
            actual_counts.append(count)
        
        bin_centers = [(time_bins[i] + time_bins[i+1])/2 for i in range(len(time_bins)-1)]
        
        # 下图：实际生成的无人机数量
        ax2.bar(bin_centers, actual_counts, width=window_size*0.8, 
                alpha=0.7, color='green', edgecolor='black')
        ax2.set_title(f'Actual Drone Generation (per {window_size}s window)', 
                      fontsize=18, fontweight='bold')
        ax2.set_xlabel('Time (seconds)', fontsize=16)
        ax2.set_ylabel('Number of Drones', fontsize=16)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # 计算统计信息
        total_drones = len(monitor.all_packets)
        avg_per_window = np.mean(actual_counts) if actual_counts else 0
        max_per_window = max(actual_counts) if actual_counts else 0
        
        stats_text = f'Total: {total_drones}\nAvg per window: {avg_per_window:.1f}\nMax per window: {max_per_window}'
        ax2.text(0.98, 0.98, stats_text, transform=ax2.transAxes,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle="round,pad=0.5", facecolor='lightyellow', alpha=0.8),
                fontsize=14)
        
        # 准备返回的统计数据
        generation_stats = {
            'window_size': window_size,
            'time_bins': time_bins.tolist(),
            'bin_centers': bin_centers,
            'actual_counts': actual_counts,
            'total_drones': total_drones,
            'avg_per_window': float(avg_per_window),
            'max_per_window': int(max_per_window),
            'simulation_start_time': simulation_start_time
        }
    
    plt.tight_layout()
    plt.savefig(f'generation_rate_{demand_pattern}.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return generation_stats



def run_simulation(network, duration=5, collect_interval=1.0, debug_mode=False,
                   demand_pattern='uniform', peak_rate=0.8, base_rate=0.05,
                   generation_end_ratio=1.0, cooldown_duration=0.0,
                   routing_policy='bfs', alpha=2.0, beta=2, threshold=0.7,
                   region_rates=None, flow_matrix=None, max_scan_slots=5,
                   time_scale=10.0):
    """运行网络模拟，并收集网络状态数据

    Args:
        network: 无人机网络对象
        duration: 模拟持续时间(分钟)
        collect_interval: 数据收集间隔(秒)
        debug_mode: 调试模式,如果为True,则只生成一架无人机
        demand_pattern: 需求模式 ('uniform', 'bimodal', 'rush_hour', 'controlled')
            - 'controlled': 与 region_rates / flow_matrix 配合使用，泊松到达
        peak_rate: 高峰期生成概率（仅用于 bimodal/rush_hour）
        base_rate: 低谷期生成概率（仅用于 bimodal/rush_hour）
        generation_end_ratio: 在总时长的多少比例时停止生成 (0-1)
        cooldown_duration: 停止生成后继续运行的时长(分钟)
        routing_policy: 路由策略 ('bfs', 'latency', 'congestion', 'hybrid')
        alpha: 拥塞惩罚系数（仅用于congestion/hybrid）
        beta: 非线性放大因子（仅用于congestion/hybrid）
        threshold: 混合策略切换阈值（仅用于hybrid）
        region_rates: 每区域每分钟平均生成架次（泊松到达，指数分布间隔）。
            - 单个 float：所有区域相同速率，例如 region_rates=2.0
            - dict：逐区域指定，例如 {'R1': 2.0, 'R2': 2.0, 'R3': 2.0}
            - 到达间隔 ~ Exp(rate/60) 秒，均值=60/rate 秒
            - 传入此参数时自动启用 'controlled' 模式
        flow_matrix: 精细 OD 流量矩阵（每分钟平均架次，泊松到达）。
            例如： {('R1','R2'): 1.0, ('R1','R3'): 1.0, ...}
            - 泊松到达，最终 OD 对进入 EdgeRouter 排队预订
            - 传入此参数时自动启用 'controlled' 模式
        time_scale: 仿真时间倍率；例如 10 表示仿真时间以约 10 倍速度推进
    """

        # 设置路由策略（含绕路阈值）
    network.set_routing_policy(routing_policy, alpha, beta, threshold, max_scan_slots)
    logger.info(f"开始运行模拟，持续{duration}分钟，需求模式: {demand_pattern}")
    logger.info(f"生成阶段: 前{generation_end_ratio*100:.0f}%时长，冷却阶段: {cooldown_duration}分钟")
    
    # 创建网络监视器和统计数据
    monitor = NetworkMonitor(network)
    network.monitor = monitor
    generated_attempts = 0
    successful_generations = 0 
    booking_failures = 0 
    
    # 添加生成率记录
    generation_rates = []
    generation_times = []

    start_time = simulation_clock.start(time_scale)
    logger.info(f"仿真时钟倍率: {time_scale:g}x")
    generation_end_time = start_time + duration * 60 * generation_end_ratio  # 生成结束时间
    end_time = generation_end_time + cooldown_duration * 60  # 总结束时间（生成结束+冷却时长）
    total_duration = duration * 60 * generation_end_ratio  # 生成阶段的总时长（用于计算双峰）
    next_collect_time = start_time

    # ── 泊松调度模式初始化 ──────────────────────────────────────────────────
    # 若传入 region_rates 或 flow_matrix，则强制使用 'controlled' 模式
    if region_rates is not None or flow_matrix is not None:
        demand_pattern = 'controlled'
    if isinstance(region_rates, (int, float)):
        region_rates = {rid: float(region_rates) for rid in network.regions}
    # 泊松过程：首次间隔也从 Exp(λ) 采样
    next_region_gen_times = {}
    if region_rates:
        for rid, rate in region_rates.items():
            if rate > 0:
                next_region_gen_times[rid] = start_time + random.expovariate(rate / 60.0)
    next_flow_gen_times = {}
    if flow_matrix:
        for (src_rid, dst_rid), rate in flow_matrix.items():
            if rate > 0:
                next_flow_gen_times[(src_rid, dst_rid)] = start_time + random.expovariate(rate / 60.0)
    # ────────────────────────────────────────────────────────────────────────

    # Debug模式：只生成一架无人机
    if debug_mode:
        all_end_nodes = []
        for region in network.regions.values():
            all_end_nodes.extend(region.end_nodes)
        
        if len(all_end_nodes) >= 2:
            source = all_end_nodes[1]
            destination = all_end_nodes[7]
            
            logger.info(f"调试模式：生成单架无人机从 {source.node_id} 到 {destination.node_id}")
            source.generate_packet(destination, network)
            
            if len(source.queue) > 0:
                new_packet = source.queue[-1]
                monitor.add_packet(new_packet)
                logger.info(f"成功生成无人机 {new_packet.packet_id}")
                
                route_str = " -> ".join([node.node_id for node in [source] + new_packet.route])
                logger.info(f"规划路径: {route_str}")
            else:
                logger.error("无人机生成失败")
    
    generation_stopped = False  # 标记是否已停止生成
    
    # 运行模拟循环
    while simulation_clock.time() < end_time:
        current_time = simulation_clock.time()
        elapsed_time = current_time - start_time  # 已运行时间(秒)
        
        # 定期收集数据
        if current_time >= next_collect_time:
            monitor.collect_data(network, elapsed_time)
            next_collect_time = current_time + collect_interval
        
        # 检查是否应该停止生成
        if not generation_stopped and current_time >= generation_end_time:
            generation_stopped = True
            logger.info(f"⏸️  无人机生成阶段结束 (已运行 {elapsed_time/60:.1f} 分钟)")
            logger.info(f"📊 生成统计: 尝试={generated_attempts}, 成功={successful_generations}, 失败={booking_failures}")
            logger.info(f"🕒 进入冷却阶段，持续 {cooldown_duration} 分钟，等待所有无人机完成...")
            
        # 如果不是调试模式且还在生成阶段，根据需求模式生成无人机
        if not debug_mode and not generation_stopped:
            if demand_pattern == 'controlled':
                # ── 泊松调度模式 ───────────────────────────────────────────────

                # 1. 基于 region_rates：泊松到达，目的地随机选取
                for rid, rate in (region_rates or {}).items():
                    if rate <= 0 or rid not in next_region_gen_times:
                        continue
                    if current_time >= next_region_gen_times[rid]:
                        next_region_gen_times[rid] += random.expovariate(rate / 60.0)
                        src_region = network.regions.get(rid)
                        if not src_region or not src_region.end_nodes:
                            continue
                        src = random.choice(src_region.end_nodes)
                        other_nodes = [
                            n for r in network.regions.values()
                            for n in r.end_nodes if n != src
                        ]
                        if not other_nodes:
                            continue
                        dst = random.choice(other_nodes)
                        generated_attempts += 1
                        q_before = len(src.queue)
                        src.generate_packet(dst, network)
                        if len(src.queue) > q_before:
                            successful_generations += 1
                            monitor.add_packet(src.queue[-1])
                            generation_rates.append(rate / 60.0)
                            generation_times.append(elapsed_time)
                        else:
                            booking_failures += 1

                # 2. 基于 flow_matrix：指定 OD 对泊松到达
                for (src_rid, dst_rid), rate in (flow_matrix or {}).items():
                    key = (src_rid, dst_rid)
                    if rate <= 0 or key not in next_flow_gen_times:
                        continue
                    if current_time >= next_flow_gen_times[key]:
                        next_flow_gen_times[key] += random.expovariate(rate / 60.0)
                        src_region = network.regions.get(src_rid)
                        dst_region = network.regions.get(dst_rid)
                        if not src_region or not src_region.end_nodes:
                            continue
                        if not dst_region or not dst_region.end_nodes:
                            continue
                        src = random.choice(src_region.end_nodes)
                        if src_rid == dst_rid:
                            dst_candidates = [n for n in dst_region.end_nodes if n != src]
                            if not dst_candidates:
                                continue
                            dst = random.choice(dst_candidates)
                        else:
                            dst = random.choice(dst_region.end_nodes)
                        generated_attempts += 1
                        q_before = len(src.queue)
                        src.generate_packet(dst, network)
                        if len(src.queue) > q_before:
                            successful_generations += 1
                            monitor.add_packet(src.queue[-1])
                            generation_rates.append(rate / 60.0)
                            generation_times.append(elapsed_time)
                        else:
                            booking_failures += 1

            else:
                # ── 概率生成模式（uniform / bimodal / rush_hour）────────────────────
                if demand_pattern == 'uniform':
                    generation_probability = 0.15
                elif demand_pattern == 'bimodal':
                    generation_probability = get_bimodal_generation_rate(
                        elapsed_time, total_duration, peak_rate, base_rate
                    )
                elif demand_pattern == 'rush_hour':
                    normalized_time = elapsed_time / total_duration
                    peak_center = 0.3
                    peak_width = 0.1
                    peak_factor = np.exp(-((normalized_time - peak_center) ** 2) / (2 * peak_width ** 2))
                    generation_probability = base_rate + (peak_rate - base_rate) * peak_factor
                else:
                    generation_probability = 0.15

                generation_rates.append(generation_probability)
                generation_times.append(elapsed_time)

                if random.random() < generation_probability:
                    all_end_nodes = []
                    for region in network.regions.values():
                        all_end_nodes.extend(region.end_nodes)
                    if len(all_end_nodes) >= 2:
                        source, destination = random.sample(all_end_nodes, 2)
                        generated_attempts += 1
                        queue_length_before = len(source.queue)
                        source.generate_packet(destination, network)
                        if len(source.queue) > queue_length_before:
                            successful_generations += 1
                            new_packet = source.queue[-1]
                            monitor.add_packet(new_packet)
                        else:
                            booking_failures += 1
        
        # 更新网络状态（无论是否在生成阶段都要更新）
        network.update_network()
        
        # 在冷却阶段，检查是否所有无人机都已完成
        if generation_stopped and not debug_mode:
            # 统计未完成的无人机
            incomplete_count = sum(1 for p in monitor.all_packets if p.arrival_time is None)
            
            # 每10秒打印一次进度（可选）
            if int(elapsed_time) % 10 == 0:
                logger.debug(f"冷却阶段进度: {incomplete_count} 架无人机仍在飞行中")
            
            # 如果所有无人机都已完成，提前结束
            if incomplete_count == 0:
                logger.info(f"✅ 所有无人机已完成飞行，提前结束冷却阶段")
                logger.info(f"总运行时间: {elapsed_time/60:.2f} 分钟")
                break
        
        # 检查是否所有无人机都已完成（Debug模式）
        if debug_mode:
            all_completed = True
            for packet in monitor.all_packets:
                if packet.arrival_time is None:
                    all_completed = False
                    break
            
            if all_completed and len(monitor.all_packets) > 0:
                logger.info("所有无人机已完成飞行，提前结束模拟")
                break
        
        simulation_clock.sleep(0.1)
    
    # 保存生成率数据到monitor
    monitor.generation_rates = generation_rates
    monitor.generation_times = generation_times
    monitor.demand_pattern = demand_pattern
    monitor.peak_rate = peak_rate
    monitor.base_rate = base_rate
    
    # 打印最终统计信息
    total_elapsed = simulation_clock.time() - start_time
    completed_count = sum(1 for p in monitor.all_packets if p.arrival_time is not None)
    incomplete_count = len(monitor.all_packets) - completed_count
    
    logger.info(f"=== 模拟完成 ===")
    logger.info(f"总运行时间: {total_elapsed/60:.2f} 分钟")
    logger.info(f"生成阶段: {(generation_end_time - start_time)/60:.2f} 分钟")
    logger.info(f"冷却阶段: {(simulation_clock.time() - generation_end_time)/60:.2f} 分钟")
    logger.info(f"")
    logger.info(f"=== 无人机生成统计 ===")
    logger.info(f"生成尝试次数: {generated_attempts}")
    logger.info(f"成功生成: {successful_generations}")
    logger.info(f"预订失败: {booking_failures}")
    logger.info(f"成功率: {successful_generations/generated_attempts*100:.1f}%" if generated_attempts > 0 else "N/A")
    logger.info(f"")
    logger.info(f"=== 无人机完成统计 ===")
    logger.info(f"已完成: {completed_count}/{len(monitor.all_packets)} ({completed_count/len(monitor.all_packets)*100:.1f}%)")
    logger.info(f"未完成: {incomplete_count}/{len(monitor.all_packets)}")

    simulation_clock.stop()

    # 终端摘要
    print(f"\n✅ 模拟完成！总运行时间: {total_elapsed/60:.2f} 分钟")
    print(f"   生成: {successful_generations} 架 (失败 {booking_failures}), 完成: {completed_count}/{len(monitor.all_packets)}")
    print(f"   正在生成图表...")

    # 可视化和导出数据
    monitor.plot_link_loads_by_type()
    monitor.plot_edge_router_queue_lengths()
    
    # 绘制生成率曲线并保存统计数据
    generation_stats = plot_generation_rate_curve(monitor, demand_pattern)
    if generation_stats:
        monitor.generation_stats = generation_stats
    
    
    status_counts = monitor.export_to_excel('drone_simulation_data.xlsx')
    logger.info(f"无人机状态统计: {status_counts}")
    
    if debug_mode and len(monitor.all_packets) > 0:
        packet = monitor.all_packets[0]
        logger.info(f"无人机 {packet.packet_id} 路径详情:")
        logger.info(f"计划路径: {monitor.format_route_with_links(packet.initial_route_nodes, packet.initial_route_links)}")
        logger.info(f"实际路径: {monitor.format_actual_path(packet.actual_path_nodes, packet.actual_path_links)}")
        logger.info(f"队列时间: {packet.total_queue_time}秒")
        logger.info(f"飞行时间: {packet.total_flight_time}秒")
    
    
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    json_filename = f'test_{demand_pattern}_{timestamp}.json'
    save_monitor_json(monitor, json_filename)
    print(f"   图表和数据已保存 ✔")
    return monitor



# 主函数
if __name__ == "__main__":
    # 设置固定的随机种子
    random.seed(42)  # 可以使用任何整数
    np.random.seed(42)

    logger.info("启动无人机网络模拟系统")
    print("🚀 启动无人机网络模拟系统...")
    network = create_test_network()


    plot_drone_network(network)

    # 运行模拟并获取返回的 monitor
    # ── 选择无人机生成模式 ─────────────────────────────────────────────────
    # 【A】region_rates：每区域 N 架/min，泊松到达，目的地随机
    #   例：region_rates={'R1': 2.0, 'R2': 2.0, 'R3': 2.0}
    # 【B】flow_matrix：精细 OD 对，泊松到达
    #   例：flow_matrix={('R1','R2'): 1.0, ('R1','R3'): 1.0, ...}
    # ───────────────────────────────────────────────────────────────────────
    # OD需求量，单位：架/分钟；每个方向独立设置。
    flow_matrix = {
        ('R1', 'R2'): 8.0,
        ('R1', 'R3'): 0.0,  # 热点OD
        ('R1', 'R4'): 0.0,
        ('R1', 'R5'): 4.0,
        ('R2', 'R1'): 0.0,
        ('R2', 'R3'): 8.0,
        ('R2', 'R4'): 0.0,
        ('R2', 'R5'): 0.0,
        ('R3', 'R1'): 0.0,  # 热点OD反向流量，独立于R1→R3
        ('R3', 'R2'): 0.0,
        ('R3', 'R4'): 8.0,
        ('R3', 'R5'): 0.0,
        ('R4', 'R1'): 0.0,
        ('R4', 'R2'): 0.0,
        ('R4', 'R3'): 0.0,
        ('R4', 'R5'): 8.0,
        ('R5', 'R1'): 0.0,
        ('R5', 'R2'): 0.0,
        ('R5', 'R3'): 0.0,
        ('R5', 'R4'): 0.0,
    }

    monitor = run_simulation(
        network,           
        duration=15,
        time_scale=10.0,
        cooldown_duration=0,
        debug_mode=False,
        demand_pattern='controlled',
        # region_rates={'R1': 2.0, 'R2': 2.0, 'R3': 2.0},  # 每区域 2 架/min，目的地随机
        flow_matrix=flow_matrix,
        routing_policy='latency',
    )
    # save_monitor_json(monitor, 'test_toy_TB_OT_partialmesh_010.json')
    save_monitor_json(monitor, 'New_yitiaoxian_BP_fullconnected_8888-4_noise.json')





