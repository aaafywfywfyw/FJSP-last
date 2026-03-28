import sys
def parse_Jobset(path):
    file_Jobset = open(path, 'r')
    firstLine = file_Jobset.readline()
    firstLineValues = list(map(int, firstLine.split()[0:2]))
    job_num = firstLineValues[0]
    machine_num = firstLineValues[1]
    jobs = []

    for i in range(job_num):
        currentLine = file_Jobset.readline()
        currentLineValues = list(map(int, currentLine.split()))
        operations = []
        j = 1
        while j < len(currentLineValues):
            k = currentLineValues[j]
            j = j+1
            operation = []
            for ik in range(k):
                machine = currentLineValues[j]
                j = j+1
                machinetime = currentLineValues[j]
                j = j+1
                operation.append([machine, machinetime])
            operations.append(operation)
        jobs.append(operations)

    file_Jobset.close()

    print("job_num:",job_num)
    print("machine_num:",machine_num)
    # print("jobs",jobs)

    job = []
    for j in range(job_num):
        job.extend([j+ 1] * len(jobs[j]))

    print('job',job)

    # 用于存储最终结果的大列表
    Tmachinetime = []
    # 将每个作业的操作展平并加入到大列表中
    for j in jobs:
        for operation in j:
            Tmachinetime.append([item for sublist in operation for item in sublist])
    # 输出最终的结果
    print("TmachinetimeÏ",Tmachinetime)

    return job_num, machine_num, job, Tmachinetime



#parameters = parse_Jobset(sys.argv[1])
#job_num, machine_num, job, Tmachinetime = parse_Jobset('../FJSPT_2025/data_all/2Deroussi_and_Norre/DN09.txt')


