# AL-2002 Artificial Intelligence
# Module 3: Automated Exam Management System
# K-Means Clustering for Seating Plan, Faculty Allocation & Time Slot Management

import numpy as np
import pandas as pd
import random
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


def generate_student_data(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    domains    = ['Computer Science', 'Artificial Intelligence', 'Business Analytics',
                  'Software Engineering', 'Electrical Engineering']
    batches    = [19, 20, 21, 22, 23]
    students   = []
    student_id = 1001
    for batch in batches:
        for _ in range(random.randint(480, 520)):
            students.append({
                'student_id': student_id,
                'name'      : "Student_" + str(student_id),
                'batch'     : batch,
                'domain'    : random.choice(domains)
            })
            student_id += 1
    df = pd.DataFrame(students)
    print("[INFO] Generated " + str(len(df)) + " students across " + str(len(batches)) + " batches")
    return df


def generate_room_data():
    rooms = []
    for i in range(1, 31):
        rooms.append({
            'room_id'  : i,
            'room_name': "Room-" + str(i).zfill(2),
            'capacity' : 25 if i % 5 == 0 else random.randint(30, 35),
            'floor'    : (i - 1) // 10 + 1
        })
    df = pd.DataFrame(rooms)
    print("[INFO] Generated " + str(len(df)) + " rooms | Total capacity: " + str(df['capacity'].sum()))
    return df


def generate_faculty_data():
    domains = ['Computer Science', 'Artificial Intelligence', 'Business Analytics',
               'Software Engineering', 'Electrical Engineering']
    faculty = []
    fid = 1
    for domain in domains:
        for _ in range(random.randint(8, 12)):
            faculty.append({
                'faculty_id'      : fid,
                'name'            : "Prof_" + domain[:2].upper() + "_" + str(fid).zfill(2),
                'domain'          : domain,
                'experience_years': random.randint(2, 20)
            })
            fid += 1
    df = pd.DataFrame(faculty)
    print("[INFO] Generated " + str(len(df)) + " faculty members")
    return df


def preprocess_data(students_df):
    df             = students_df.copy()
    domain_encoder = LabelEncoder()
    batch_encoder  = LabelEncoder()
    df['domain_encoded'] = domain_encoder.fit_transform(df['domain'])
    df['batch_encoded']  = batch_encoder.fit_transform(df['batch'])
    features        = df[['batch_encoded', 'domain_encoded']].values
    scaler          = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    print("[INFO] Preprocessed data shape: " + str(features_scaled.shape))
    return features_scaled, df, (domain_encoder, batch_encoder, scaler)


def determine_optimal_clusters(features, max_clusters=40):
    inertias = []
    K_range  = range(2, max_clusters + 1)
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(features)
        inertias.append(km.inertia_)
    elbow_idx = np.argmax(np.diff(np.diff(inertias))) + 2
    optimal_k = elbow_idx if elbow_idx >= 25 else 30
    print("[INFO] Optimal clusters: " + str(optimal_k))
    return optimal_k, inertias, list(K_range)


def perform_clustering(features, n_clusters):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10, max_iter=300)
    labels = kmeans.fit_predict(features)
    print("[INFO] Clustering done | Inertia: " + str(round(kmeans.inertia_, 2)))
    return labels, kmeans


def analyze_clusters(students_df, labels):
    df            = students_df.copy()
    df['cluster'] = labels
    stats         = df.groupby('cluster').agg(
        {'student_id': 'count', 'batch': lambda x: list(x.unique()), 'domain': lambda x: list(x.unique())}
    ).reset_index()
    stats.columns = ['cluster', 'size', 'batches', 'domains']
    dom = df.groupby('cluster')['domain'].agg(lambda x: x.mode()[0]).reset_index()
    bat = df.groupby('cluster')['batch'].agg(lambda x: x.mode()[0]).reset_index()
    stats = stats.merge(dom, on='cluster').merge(bat, on='cluster')
    stats.rename(columns={'domain': 'dominant_domain', 'batch': 'dominant_batch'}, inplace=True)
    print("[INFO] Avg cluster size: " + str(round(stats['size'].mean(), 1)))
    return stats


def generate_seating_plan(students_df, labels, rooms_df, cluster_stats):
    df                         = students_df.copy()
    df['cluster']              = labels
    rooms                      = rooms_df.copy()
    rooms['remaining']         = rooms['capacity']
    rooms['assigned_students'] = [[] for _ in range(len(rooms))]
    cluster_sizes              = df.groupby('cluster').size().sort_values(ascending=False)
    seating_plan               = {}
    unassigned                 = []

    for cluster_id in cluster_sizes.index:
        cluster_students = df[df['cluster'] == cluster_id].copy()
        cluster_size     = len(cluster_students)
        suitable_rooms   = rooms[rooms['remaining'] >= cluster_size]

        if not suitable_rooms.empty:
            best_idx = (suitable_rooms['remaining'] - cluster_size).idxmin()
            room_id  = rooms.loc[best_idx, 'room_id']
            rooms.at[best_idx, 'assigned_students'].extend(cluster_students['student_id'].tolist())
            rooms.at[best_idx, 'remaining'] -= cluster_size
            seating_plan[room_id] = {'cluster': cluster_id, 'students': cluster_students, 'count': cluster_size}
        else:
            remaining_students = cluster_students.copy()
            while len(remaining_students) > 0:
                available = rooms[rooms['remaining'] > 0]
                if available.empty:
                    unassigned.extend(remaining_students['student_id'].tolist())
                    break
                best_idx     = available['remaining'].idxmax()
                cap          = rooms.loc[best_idx, 'remaining']
                assign_count = min(cap, len(remaining_students))
                to_assign    = remaining_students.iloc[:assign_count]
                remaining_students = remaining_students.iloc[assign_count:]
                room_id      = rooms.loc[best_idx, 'room_id']
                rooms.at[best_idx, 'assigned_students'].extend(to_assign['student_id'].tolist())
                rooms.at[best_idx, 'remaining'] -= assign_count
                if room_id not in seating_plan:
                    seating_plan[room_id] = {'cluster': str(cluster_id) + "_split", 'students': to_assign, 'count': assign_count}
                else:
                    seating_plan[room_id]['students'] = pd.concat([seating_plan[room_id]['students'], to_assign])
                    seating_plan[room_id]['count'] += assign_count

    total = sum(len(rooms.loc[rooms['room_id'] == rid, 'assigned_students'].iloc[0]) for rid in rooms['room_id'])
    print("[INFO] " + str(total) + " students assigned to " + str(len(seating_plan)) + " rooms")
    if unassigned:
        print("[WARNING] " + str(len(unassigned)) + " students unassigned!")
    return seating_plan, rooms


def optimize_seating_arrangement(seating_plan, rooms_df):
    optimized = {}
    for room_id, plan in seating_plan.items():
        students      = plan['students'].copy()
        room_capacity = rooms_df[rooms_df['room_id'] == room_id]['capacity'].iloc[0]
        students      = students.sort_values(['domain', 'batch', 'student_id'])
        cols          = 6 if room_capacity >= 30 else 5
        rows          = (room_capacity + cols - 1) // cols
        student_list  = students.to_dict('records')
        arrangement   = []
        for row in range(rows):
            arrangement.append([
                student_list[row * cols + col] if row * cols + col < len(student_list) else None
                for col in range(cols)
            ])
        optimized[room_id] = {
            'room_name'  : "Room-" + str(room_id).zfill(2),
            'capacity'   : room_capacity,
            'occupied'   : len(students),
            'empty'      : room_capacity - len(students),
            'arrangement': arrangement,
            'domains'    : students['domain'].unique().tolist(),
            'batches'    : sorted(students['batch'].unique().tolist())
        }
    print("[INFO] Seating optimized for " + str(len(optimized)) + " rooms")
    return optimized


def allocate_faculty(seating_plan, faculty_df, rooms_df):
    faculty_allocation = {}
    assigned_faculty   = set()
    faculty_pool       = {
        domain: ids.copy()
        for domain, ids in faculty_df.groupby('domain')['faculty_id'].apply(list).to_dict().items()
    }

    for room_id, plan in seating_plan.items():
        students        = plan['students']
        domains_in_room = students['domain'].unique().tolist()
        allocated       = []

        for domain in domains_in_room:
            available = [f for f in faculty_pool.get(domain, []) if f not in assigned_faculty]
            if available:
                best = faculty_df[faculty_df['faculty_id'].isin(available)].loc[
                    lambda x: x['experience_years'].idxmax(), 'faculty_id']
                allocated.append({'faculty_id': best, 'domain': domain, 'role': 'Primary'})
                assigned_faculty.add(best)
                faculty_pool[domain].remove(best)

        if len(students) > 30 and len(allocated) < 3:
            for domain in domains_in_room:
                if len(allocated) >= 3:
                    break
                available = [f for f in faculty_pool.get(domain, []) if f not in assigned_faculty]
                if available:
                    extra = faculty_df[faculty_df['faculty_id'].isin(available)].loc[
                        lambda x: x['experience_years'].idxmax(), 'faculty_id']
                    allocated.append({'faculty_id': extra, 'domain': domain, 'role': 'Assistant'})
                    assigned_faculty.add(extra)
                    faculty_pool[domain].remove(extra)

        faculty_allocation[room_id] = allocated

    print("[INFO] Faculty allocated: " + str(sum(len(v) for v in faculty_allocation.values())) + " assignments")
    return faculty_allocation


def generate_report(students_df, rooms_df, faculty_df, seating_plan, optimized_seating,
                    faculty_allocation, labels, cluster_stats, room_slot_map=None, output_dir="."):
    total_students = len(students_df)
    total_rooms    = len(optimized_seating)
    total_faculty  = sum(len(v) for v in faculty_allocation.values())

    lines = []
    lines.append("=" * 80)
    lines.append("AUTOMATED EXAM MANAGEMENT SYSTEM - REPORT")
    lines.append("=" * 80)
    lines.append("")
    lines.append("SUMMARY")
    lines.append("-" * 40)
    lines.append("Total Students        : " + str(total_students))
    lines.append("Rooms Used            : " + str(total_rooms) + " / " + str(len(rooms_df)))
    lines.append("Total Room Capacity   : " + str(rooms_df['capacity'].sum()))
    lines.append("Faculty Assigned      : " + str(total_faculty))
    lines.append("Avg Students per Room : " + str(round(total_students / total_rooms, 1)))
    lines.append("")
    lines.append("K-MEANS CLUSTERING")
    lines.append("-" * 40)
    lines.append("Clusters       : " + str(len(cluster_stats)))
    lines.append("Cluster Range  : " + str(cluster_stats['size'].min()) + " - " + str(cluster_stats['size'].max()))
    lines.append("Avg Cluster    : " + str(round(cluster_stats['size'].mean(), 1)))
    lines.append("")
    lines.append("DOMAIN DISTRIBUTION")
    lines.append("-" * 40)
    for domain, count in students_df['domain'].value_counts().items():
        lines.append("  " + domain + ": " + str(count) + " (" + str(round(count/total_students*100, 1)) + "%)")
    lines.append("")
    lines.append("BATCH DISTRIBUTION")
    lines.append("-" * 40)
    for batch, count in students_df['batch'].value_counts().sort_index().items():
        lines.append("  Batch " + str(batch) + ": " + str(count) + " (" + str(round(count/total_students*100, 1)) + "%)")
    lines.append("")
    lines.append("ROOM-WISE SEATING PLAN")
    lines.append("-" * 40)

    for room_id in sorted(optimized_seating.keys()):
        room    = optimized_seating[room_id]
        faculty = faculty_allocation.get(room_id, [])
        lines.append("")
        lines.append("Room " + str(room_id) + " (" + room['room_name'] + ")")
        lines.append("  Capacity: " + str(room['capacity']) + " | Occupied: " + str(room['occupied']) + " | Empty: " + str(room['empty']))
        lines.append("  Domains : " + ", ".join(room['domains']))
        lines.append("  Batches : " + ", ".join(map(str, room['batches'])))
        if faculty:
            fnames = [faculty_df[faculty_df['faculty_id'] == f['faculty_id']]['name'].iloc[0]
                      + " (" + f['role'] + ")" for f in faculty]
            lines.append("  Faculty : " + ", ".join(fnames))
        else:
            lines.append("  Faculty : NONE ASSIGNED")
        if room_slot_map and room_id in room_slot_map:
            lines.append("  Slot    : " + room_slot_map[room_id]['full_label'])

    lines.append("")
    lines.append("=" * 80)
    lines.append("END OF REPORT")
    lines.append("=" * 80)

    report_text = "\n".join(lines)
    with open(output_dir + "/exam_management_report.txt", "w") as f:
        f.write(report_text)
    print("[INFO] Report saved to exam_management_report.txt")
    return report_text


def visualize_clusters(students_df, labels, kmeans, output_dir="."):
    domain_map    = {d: i for i, d in enumerate(students_df['domain'].unique())}
    batch_map     = {b: i for i, b in enumerate(sorted(students_df['batch'].unique()))}
    X             = np.array([[batch_map[b], domain_map[d]]
                               for b, d in zip(students_df['batch'], students_df['domain'])])
    pca           = PCA(n_components=2)
    X_pca         = pca.fit_transform(X)
    fig, axes     = plt.subplots(1, 2, figsize=(16, 7))

    sc1 = axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='tab20', alpha=0.6, s=20)
    axes[0].set_title('K-Means Clusters (PCA)')
    axes[0].set_xlabel('PC1 (' + str(round(pca.explained_variance_ratio_[0]*100, 1)) + '%)')
    axes[0].set_ylabel('PC2 (' + str(round(pca.explained_variance_ratio_[1]*100, 1)) + '%)')
    plt.colorbar(sc1, ax=axes[0], label='Cluster ID')

    domain_colors = [domain_map[d] for d in students_df['domain']]
    axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=domain_colors, cmap='Set1', alpha=0.6, s=20)
    axes[1].set_title('Students by Domain (PCA)')
    axes[1].set_xlabel('PC1 (' + str(round(pca.explained_variance_ratio_[0]*100, 1)) + '%)')
    axes[1].set_ylabel('PC2 (' + str(round(pca.explained_variance_ratio_[1]*100, 1)) + '%)')

    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(facecolor=plt.cm.Set1(i/len(domain_map)), label=d)
                             for d, i in domain_map.items()], loc='best', fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir + "/cluster_visualization.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("[INFO] Cluster visualization saved")


def visualize_elbow_method(K_range, inertias, optimal_k, output_dir="."):
    plt.figure(figsize=(10, 6))
    plt.plot(K_range, inertias, 'bo-', linewidth=2, markersize=6)
    plt.axvline(x=optimal_k, color='r', linestyle='--', label='Optimal K = ' + str(optimal_k))
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('Inertia')
    plt.title('Elbow Method for Optimal K')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir + "/elbow_curve.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("[INFO] Elbow curve saved")


def visualize_seating_heatmap(optimized_seating, output_dir="."):
    room_ids    = sorted(optimized_seating.keys())
    capacities  = [optimized_seating[rid]['capacity'] for rid in room_ids]
    occupied    = [optimized_seating[rid]['occupied']  for rid in room_ids]
    utilization = [o/c*100 for o, c in zip(occupied, capacities)]
    colors      = ['green' if u >= 80 else 'orange' if u >= 60 else 'red' for u in utilization]
    fig, axes   = plt.subplots(2, 1, figsize=(14, 10))

    axes[0].bar(range(len(room_ids)), occupied, color=colors, alpha=0.7, label='Occupied')
    axes[0].bar(range(len(room_ids)), [c-o for c, o in zip(capacities, occupied)],
                bottom=occupied, color='lightgray', alpha=0.5, label='Empty')
    axes[0].set_xticks(range(len(room_ids)))
    axes[0].set_xticklabels(["R" + str(rid) for rid in room_ids], rotation=45, fontsize=8)
    axes[0].set_ylabel('Seats')
    axes[0].set_title('Room Occupancy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')

    axes[1].bar(range(len(room_ids)), utilization, color=colors, alpha=0.7)
    axes[1].axhline(y=80, color='green', linestyle='--', alpha=0.5, label='Target 80%')
    axes[1].set_xticks(range(len(room_ids)))
    axes[1].set_xticklabels(["R" + str(rid) for rid in room_ids], rotation=45, fontsize=8)
    axes[1].set_ylabel('Utilization %')
    axes[1].set_title('Room Utilization Rate')
    axes[1].set_ylim(0, 105)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_dir + "/room_utilization.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("[INFO] Room utilization visualization saved")


def visualize_faculty_distribution(faculty_allocation, faculty_df, output_dir="."):
    domain_counts = {}
    for faculty_list in faculty_allocation.values():
        for f in faculty_list:
            domain_counts[f['domain']] = domain_counts.get(f['domain'], 0) + 1

    domains = list(domain_counts.keys())
    counts  = list(domain_counts.values())
    colors  = plt.cm.Set3(np.linspace(0, 1, len(domains)))
    fig, ax = plt.subplots(figsize=(10, 6))
    bars    = ax.bar(domains, counts, color=colors, alpha=0.8, edgecolor='black')
    ax.set_ylabel('Faculty Assignments')
    ax.set_title('Faculty Allocation by Domain')
    ax.set_xticklabels(domains, rotation=15, ha='right')
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                str(int(bar.get_height())), ha='center', va='bottom', fontsize=10)
    plt.tight_layout()
    plt.savefig(output_dir + "/faculty_distribution.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("[INFO] Faculty distribution saved")


# Time slot constants
EXAM_DAYS   = ["Day 1 (Mon)", "Day 2 (Tue)", "Day 3 (Wed)"]
EXAM_SLOTS  = ["Slot A (08:00 - 10:00)", "Slot B (11:00 - 13:00)"]
TOTAL_SLOTS = len(EXAM_DAYS) * len(EXAM_SLOTS)


def generate_time_slots():
    slots   = []
    slot_id = 1
    for day in EXAM_DAYS:
        for slot in EXAM_SLOTS:
            slots.append({
                'slot_id'   : slot_id,
                'day'       : day,
                'slot_label': slot,
                'full_label': day + " | " + slot
            })
            slot_id += 1
    print("[INFO] Generated " + str(len(slots)) + " time slots")
    return slots


def assign_time_slots(seating_plan, rooms_df, students_df):
    time_slots        = generate_time_slots()
    slot_schedule     = {s['slot_id']: [] for s in time_slots}
    room_slot_map     = {}
    batch_slot_assign = {}
    slot_cycle        = 1

    for room_id, plan in seating_plan.items():
        dominant_batch = plan['students']['batch'].mode()[0]

        if dominant_batch not in batch_slot_assign:
            batch_slot_assign[dominant_batch] = slot_cycle
            slot_cycle = (slot_cycle % TOTAL_SLOTS) + 1

        assigned_slot = batch_slot_assign[dominant_batch]

        if len(slot_schedule[assigned_slot]) >= 5:
            assigned_slot = min(slot_schedule, key=lambda s: len(slot_schedule[s]))

        slot_schedule[assigned_slot].append(room_id)
        slot_info = next(s for s in time_slots if s['slot_id'] == assigned_slot)
        room_slot_map[room_id] = {
            'slot_id'       : assigned_slot,
            'day'           : slot_info['day'],
            'slot_label'    : slot_info['slot_label'],
            'full_label'    : slot_info['full_label'],
            'dominant_batch': dominant_batch,
            'student_count' : len(plan['students'])
        }

    print("[INFO] Time slots assigned for " + str(len(room_slot_map)) + " rooms")
    for sid, rooms in slot_schedule.items():
        label = next(s['full_label'] for s in time_slots if s['slot_id'] == sid)
        print("  Slot " + str(sid) + " (" + label + "): " + str(len(rooms)) + " rooms")
    return slot_schedule, room_slot_map


def detect_slot_conflicts(room_slot_map, seating_plan):
    conflicts     = []
    slot_to_rooms = {}
    for room_id, info in room_slot_map.items():
        slot_to_rooms.setdefault(info['slot_id'], []).append(room_id)

    for slot_id, rooms in slot_to_rooms.items():
        seen = {}
        for room_id in rooms:
            if room_id not in seating_plan:
                continue
            for sid in seating_plan[room_id]['students']['student_id']:
                if sid in seen:
                    conflicts.append("CONFLICT: Student " + str(sid) +
                                     " in Room " + str(seen[sid]) +
                                     " AND Room " + str(room_id) +
                                     " at Slot " + str(slot_id))
                else:
                    seen[sid] = room_id

    if conflicts:
        print("[WARNING] " + str(len(conflicts)) + " conflicts found!")
        for c in conflicts:
            print("  " + c)
    else:
        print("[INFO] No scheduling conflicts. Schedule is valid.")
    return conflicts


def generate_time_slot_report(room_slot_map, seating_plan, optimized_seating,
                               faculty_allocation, faculty_df):
    slot_groups = {}
    for room_id, info in room_slot_map.items():
        key = (info['slot_id'], info['full_label'])
        slot_groups.setdefault(key, []).append(room_id)

    lines = []
    lines.append("=" * 80)
    lines.append("EXAM TIME SLOT SCHEDULE")
    lines.append("=" * 80)

    for (slot_id, full_label), rooms in sorted(slot_groups.items()):
        lines.append("")
        lines.append("SLOT " + str(slot_id) + ": " + full_label)
        lines.append("-" * 60)
        total_in_slot = 0
        for room_id in sorted(rooms):
            room      = optimized_seating.get(room_id, {})
            info      = room_slot_map[room_id]
            faculty   = faculty_allocation.get(room_id, [])
            occupied  = room.get('occupied', 0)
            total_in_slot += occupied
            fnames    = [faculty_df[faculty_df['faculty_id'] == f['faculty_id']]['name'].iloc[0]
                         for f in faculty]
            lines.append("  Room-" + str(room_id).zfill(2) +
                          " | Students: " + str(occupied) +
                          " | Batch: " + str(info['dominant_batch']) +
                          " | Domains: " + ", ".join(room.get('domains', [])) +
                          " | Faculty: " + (", ".join(fnames) if fnames else "None"))
        lines.append("  >> Total in slot: " + str(total_in_slot))

    lines.append("")
    lines.append("=" * 80)
    report_text = "\n".join(lines)
    print(report_text)
    return report_text


def visualize_time_slots(room_slot_map, optimized_seating, output_dir="."):
    slot_students = {}
    slot_rooms    = {}
    for room_id, info in room_slot_map.items():
        label = info['full_label']
        slot_students[label] = slot_students.get(label, 0) + optimized_seating.get(room_id, {}).get('occupied', 0)
        slot_rooms[label]    = slot_rooms.get(label, 0) + 1

    labels  = list(slot_students.keys())
    s_vals  = [slot_students[l] for l in labels]
    r_vals  = [slot_rooms[l]    for l in labels]
    colors  = plt.cm.Set2(range(len(labels)))
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    bars1 = axes[0].bar(range(len(labels)), s_vals, color=colors, alpha=0.85, edgecolor='black')
    axes[0].set_xticks(range(len(labels)))
    axes[0].set_xticklabels(labels, rotation=20, ha='right', fontsize=8)
    axes[0].set_ylabel('Students')
    axes[0].set_title('Students per Exam Slot')
    axes[0].grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars1, s_vals):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                     str(val), ha='center', va='bottom', fontsize=9)

    bars2 = axes[1].bar(range(len(labels)), r_vals, color=colors, alpha=0.85, edgecolor='black')
    axes[1].set_xticks(range(len(labels)))
    axes[1].set_xticklabels(labels, rotation=20, ha='right', fontsize=8)
    axes[1].set_ylabel('Rooms')
    axes[1].set_title('Rooms per Exam Slot')
    axes[1].grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars2, r_vals):
        axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                     str(val), ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(output_dir + "/time_slot_distribution.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("[INFO] Time slot visualization saved")


def export_seating_csv(optimized_seating, faculty_allocation, faculty_df, output_file="seating_plan.csv"):
    rows = []
    for room_id in sorted(optimized_seating.keys()):
        room   = optimized_seating[room_id]
        fnames = [faculty_df[faculty_df['faculty_id'] == f['faculty_id']]['name'].iloc[0]
                  for f in faculty_allocation.get(room_id, [])]
        rows.append({
            'room_id'        : room_id,
            'room_name'      : room['room_name'],
            'capacity'       : room['capacity'],
            'occupied'       : room['occupied'],
            'empty_seats'    : room['empty'],
            'domains'        : ', '.join(room['domains']),
            'batches'        : ', '.join(map(str, room['batches'])),
            'faculty_assigned': ', '.join(fnames) if fnames else 'None',
            'faculty_count'  : len(fnames)
        })
    df = pd.DataFrame(rows)
    df.to_csv(output_file, index=False)
    print("[INFO] Seating plan exported to " + output_file)
    return df


def run_exam_management_system():
    print("=" * 80)
    print("AUTOMATED EXAM MANAGEMENT SYSTEM - MODULE 3")
    print("=" * 80)

    print("\n[PHASE 1] DATA COLLECTION")
    students_df = generate_student_data(seed=42)
    rooms_df    = generate_room_data()
    faculty_df  = generate_faculty_data()

    print("\n[PHASE 2] PREPROCESSING")
    features_scaled, students_processed, encoders = preprocess_data(students_df)

    print("\n[PHASE 3] K-MEANS CLUSTERING")
    optimal_k, inertias, K_range = determine_optimal_clusters(features_scaled, max_clusters=40)
    labels, kmeans_model         = perform_clustering(features_scaled, optimal_k)
    cluster_stats                = analyze_clusters(students_processed, labels)

    print("\n[PHASE 4] SEATING PLAN")
    seating_plan, rooms_assigned = generate_seating_plan(students_processed, labels, rooms_df, cluster_stats)
    optimized_seating            = optimize_seating_arrangement(seating_plan, rooms_df)

    print("\n[PHASE 5] FACULTY ALLOCATION")
    faculty_allocation = allocate_faculty(seating_plan, faculty_df, rooms_df)

    print("\n[PHASE 6] TIME SLOT MANAGEMENT")
    slot_schedule, room_slot_map = assign_time_slots(seating_plan, rooms_df, students_processed)
    conflicts                    = detect_slot_conflicts(room_slot_map, seating_plan)
    generate_time_slot_report(room_slot_map, seating_plan, optimized_seating, faculty_allocation, faculty_df)

    print("\n[PHASE 7] REPORT")
    report = generate_report(students_processed, rooms_df, faculty_df, seating_plan,
                             optimized_seating, faculty_allocation, labels, cluster_stats,
                             room_slot_map=room_slot_map)

    print("\n[PHASE 8] VISUALIZATIONS")
    visualize_elbow_method(K_range, inertias, optimal_k)
    visualize_clusters(students_processed, labels, kmeans_model)
    visualize_seating_heatmap(optimized_seating)
    visualize_faculty_distribution(faculty_allocation, faculty_df)
    visualize_time_slots(room_slot_map, optimized_seating)

    print("\n" + "=" * 80)
    print("COMPLETED")
    print("=" * 80)

    return {
        'students'          : students_df,
        'rooms'             : rooms_df,
        'faculty'           : faculty_df,
        'labels'            : labels,
        'cluster_stats'     : cluster_stats,
        'seating_plan'      : seating_plan,
        'optimized_seating' : optimized_seating,
        'faculty_allocation': faculty_allocation,
        'slot_schedule'     : slot_schedule,
        'room_slot_map'     : room_slot_map,
        'report'            : report
    }


if __name__ == "__main__":
    results = run_exam_management_system()
    export_seating_csv(results['optimized_seating'], results['faculty_allocation'],
                       results['faculty'], "seating_plan.csv")
    print("\n[NOTE] PNGs and report saved to current directory.")
