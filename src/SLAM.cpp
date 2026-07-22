#include <SLAM.h>
#include <Map.h>
#include <MapManager.h>
#include <User.h>
#include <Initializer.h>
#include <Tracker.h>
#include <LocalMapper.h>
#include <LoopCloser.h>
#include <LoopCloserV3.h>
#include <FeatureTracker.h>
#include <Frame.h>
#include <KeyFrame.h>
#include <MapPoint.h>
#include <Visualizer.h>
#include <Segmentator.h>
#include <SearchPoints.h>
#include <ObjectFrame.h>
#include <Converter.h>
#include <io.h>
#include <direct.h>
#include <KeyFrameDB.h>
#include <TrafficMeter.h>   // 2026-07-17: traffic.csv 를 실제 계측기에 연결

namespace EdgeSLAM {

	SLAM::SLAM():pool(){
	
	}
	SLAM::SLAM(ThreadPool::ThreadPool* _pool):pool(_pool){
		Init();
	}
	SLAM::~SLAM(){
		GraphMapPointAndBoundingBox.Release();
	}
	FeatureDetector* Frame::Detector;
	FeatureDetector* Segmentator::Detector;
	FeatureTracker* Segmentator::Matcher;
	FeatureTracker* SearchPoints::Matcher;
	
	FeatureTracker* MapPoint::mpDist;
	DBoW3::Vocabulary* KeyFrame::mpVoc;
	DBoW3::Vocabulary* Frame::mpVoc;
	/*ORBVocabulary* KeyFrame::mpVoc;
	ORBVocabulary* Frame::mpVoc;*/
	void SLAM::Init() {
		LoadVocabulary();
		
		////�̰� ���� �ʿ�
		Segmentator::Init();
		mpInitializer = new Initializer();
		mpTracker = new Tracker();
		mpFeatureTracker = new FlannFeatureTracker(1500);
		mpLocalMapper = new LocalMapper();
		mpLoopCloser = new LoopCloser();
		mpLoopCloserV3 = new LoopCloserV3();
		mpKeyFrameDB = new KeyFrameDB(mpDBoWVoc);
		mpMapManager = new MapManager(mpKeyFrameDB, mpDBoWVoc);
		//mpVisualizer = new Visualizer(this);

		//set method
		KeyFrame::mpVoc = mpDBoWVoc;
		Frame::mpVoc = mpDBoWVoc;
		Frame::Detector = mpFeatureTracker->detector;
		Segmentator::Detector = mpFeatureTracker->detector;
		Segmentator::Matcher = mpFeatureTracker;
		MapPoint::mpDist = mpFeatureTracker;
		SearchPoints::Matcher = mpFeatureTracker;
		mpInitializer->mpFeatureTracker = mpFeatureTracker;

		mnVisID = 0;
	}
	void SLAM::LoadVocabulary() {
		mpDBoWVoc = new DBoW3::Vocabulary();
		mpDBoWVoc->load("../bin/data/orbvoc.dbow3");
		/*mpDBoWVoc = new ORBVocabulary();
		mpDBoWVoc->loadFromBinaryFile("../../bin/data/ORBvoc.bin");*/
	}
	
	void SLAM::TrackOXR(int id, std::string user, double ts) {
		pool->EnqueueJob(Tracker::TrackWithKnownPose, pool, this, id, user, ts);
	}

	void SLAM::Track(int id, std::string user, const cv::Mat& img, double ts) {
		//Tracker::Track(pool, this, id, user, img, ts);
	}
	
	void SLAM::InitVisualizer(std::string user, std::string name, int w, int h, bool _bsave, int _inc) {
		/*if (bVis)
			return;*/
		if (w < 1 || h < 1 || w > 10000 || h > 10000)
			return;
		auto pMap = mpMapManager->GetCurrentMap();
		std::cout << "find map " << pMap << std::endl;
		if (pMap && !pMap->mbVisualized) {
			std::cout << "Create Map Visualizer :: START" << std::endl;
			mpVisualizer = new Visualizer(this);
			pMap->mpVisualizer = mpVisualizer;
			std::cout << "1 = " <<w<<" "<<h << std::endl;
			pMap->mpVisualizer->Init(w, h, _bsave, _inc);
			std::cout << "2" << std::endl;
			//mptVisualizer = new std::thread(&EdgeSLAM::Visualizer::Run, mpVisualizer);
			new std::thread(&EdgeSLAM::Visualizer::Run, pMap->mpVisualizer);
			std::cout << "3" << std::endl;
			pMap->mpVisualizer->SetMap(pMap);
			std::cout << "4" << std::endl;
			pMap->mpVisualizer->strMapName = name;
			std::cout << "5" << std::endl;
			pMap->mbVisualized = true;
			std::cout << "Create Map Visualizer :: END" << std::endl;
		}
		//mpVisualizer->AddUser(GetUser(user));
	}
	
	//////////////////Multi User and Map
	void SLAM::CreateMap(std::string name, int nq) {
		auto pNewMap = mpMapManager->CreateNewMap();
		//AddMap(name, pNewMap);
		//MapQuality.Update(name, nq);
	}

	void SLAM::CreateUser(std::string _user, std::string _map, const cv::Mat& params, std::vector<bool> vbFlags) {
		auto pNewUser = new User(_user, _map, params, vbFlags);
		auto pMap = mpMapManager->GetCurrentMap();
		pNewUser->SetMap(pMap);
		pNewUser->GetMap()->AddDevice(pNewUser);
		AddMap(_user, pMap);
		AddUser(_user, pNewUser);
	}

	bool SLAM::CheckMap(std::string str){
		return mpMapManager->CountMaps() > 0;
		//return Maps.Count(str) > 0;
		/*std::unique_lock<std::mutex> lock(mMutexMapList);
		if (mmpMapList.count(str))
			return true;
		return false;*/
	}
	bool SLAM::CheckUser(std::string str){
		return Users.Count(str) > 0;
		/*std::unique_lock<std::mutex> lock(mMutexUserList);
		if (mmpConnectedUserList.count(str)) {
			return true;
		}
		return false;*/
	}
	int  SLAM::CountUser() {
		return Users.Size();
	}
	
	void SLAM::UpdateDeviceGyroSensor(std::string user, int id) {
		if (!CheckUser(user))
			return;
		pool->EnqueueJob(Tracker::UpdateDeviceGyro, this, user, id);
	}
	void SLAM::UpdateDevicePosition(std::string user, int id, double ts) {
		if (!CheckUser(user))
			return;
		pool->EnqueueJob(Tracker::ProcessDevicePosition, this, user, id, ts);
	}
	void SLAM::AddUser(std::string id, User* user) {
		//SetUserVisID(user);
		Users.Update(id, user);
		/*std::unique_lock<std::mutex> lock(mMutexUserList);
		SetUserVisID(user);
		mmpConnectedUserList[id] = user;*/
	}
	User* SLAM::GetUser(std::string id) {
		if(Users.Count(id)){
			auto pUser = Users.Get(id);
			if(!pUser->mbRemoved)
				return pUser;
		}
		return nullptr;
		/*std::unique_lock<std::mutex> lock(mMutexUserList);
		if (mmpConnectedUserList.count(id)) {
			return mmpConnectedUserList[id];
		}
		return nullptr;*/
	}
	std::vector<User*> SLAM::GetAllUsersInMap(std::string map) {
		std::vector<User*> res;
		if (!CheckMap(map))
			return res;
		////string compare

		std::map<std::string, User*> mapUserLists = Users.Get();
		/*{
			std::unique_lock<std::mutex> lock(mMutexUserList); 
			mapUserLists = mmpConnectedUserList;
		}*/
		for (auto iter = mapUserLists.begin(), iend = mapUserLists.end(); iter != iend; iter++) {
			auto user = iter->second;
			if (user->mapName != map || user->mbRemoved)
				continue;
			res.push_back(user);
		}
		return res;
	}
	void SLAM::RemoveUser(std::string id) {
		bool bDelete = false;
		{
			if (Users.Count(id)) {
				auto user = Users.Get(id);
				if (user->mbRemoved) {
					std::cout << "Doing removing process = " <<id<< std::endl;
					return;
				}
				user->mbRemoved = true;
				
				/*if (user->mnUsed > 0) {
					std::cout << "Tracking status = " << user->mnDebugTrack << std::endl;
					std::cout << "Sematic status = " << user->mnDebugSeg << std::endl;
					std::cout << "AR status = " << user->mnDebugAR << std::endl;
					std::cout << "Label status = " << user->mnDebugLabel << std::endl;
					std::cout << "Plane status = " << user->mnDebugPlane << std::endl;
				}*/
				int count = 0;
				while (user->mnUsed > 0){
					count++;
					if (count %= 200) {
						std::cout << "Tracking status = " << user->mnDebugTrack << std::endl;
						std::cout << "Sematic status = " << user->mnDebugSeg << std::endl;
						std::cout << "AR status = " << user->mnDebugAR << std::endl;
						std::cout << "Label status = " << user->mnDebugLabel << std::endl;
						std::cout << "Plane status = " << user->mnDebugPlane << std::endl;
						break;
					}
					continue;
				}
				RemoveMap(id);
				user->GetMap()->RemoveDevice(user);
				Users.Erase(id);
				delete user;
				bDelete = true;
				std::cout << "Remove user = " << id << std::endl;
			}
			/*std::unique_lock<std::mutex> lock(mMutexUserList);
			if (mmpConnectedUserList.count(id)) {
				auto user = mmpConnectedUserList[id];
				mmpConnectedUserList.erase(id);
				bDelete = true;
			}*/
		}
		/*if(bDelete)
			UpdateUserVisID();*/
	}
	int SLAM::GetConnectedDevice() {
		return Users.Size();
	}
	void SLAM::SetUserVisID(User* user){
		std::unique_lock<std::mutex> lock(mMutexVisID);
		/*if (user->mbMapping) {
			return;
		}*/
		user->SetVisID(mnVisID);
		mnVisID++;
		std::cout << user->userName << "=" << user->GetVisID() << std::endl;
	}
	void SLAM::UpdateUserVisID(){
		std::unique_lock<std::mutex> lock(mMutexVisID);
		std::map<std::string, User*> mapUserLists = Users.Get();
		/*{
			std::unique_lock<std::mutex> lock(mMutexUserList);
			mapUserLists = mmpConnectedUserList;
		}*/
		mnVisID = 0;
		for (auto iter = mapUserLists.begin(), iend = mapUserLists.end(); iter != iend; iter++) {
			auto user = iter->second;
			/*if (user->mbMapping)
				continue;*/
			user->SetVisID(mnVisID);
			mnVisID++;
		}  
	}
	void SLAM::VisualizeMatchingImage(cv::Mat& res, const std::vector<std::pair<cv::Point2f, cv::Point2f>>& vecMatches, std::string name, int vid, cv::Scalar color)
	{
		int w = res.cols;
		int h = res.rows / 2;
		cv::Rect uRect(0, 0, w,h);
		cv::Rect lRect(0, h, w,h);
		
		cv::Point2f lpt(0, h);
		for (auto pair : vecMatches) {
			auto pt1 = pair.first;
			auto pt2 = pair.second;
			cv::line(res, pt1, pt2 + lpt, color, 3);
			cv::circle(res, pt1, 5, cv::Scalar(0, 0, 255), 2);
			cv::circle(res, pt2 + lpt, 5, cv::Scalar(0, 0, 255), 2);
		}

		if (vid < 0)
			return;
		cv::Mat vis1 = res(uRect);
		cv::Mat vis2 = res(lRect);

		VisualizeImage(name, vis1, vid);
		VisualizeImage(name, vis2, vid + 1);
	}
	void SLAM::VisualizeMatchingImage(cv::Mat& res, const cv::Mat& src1, const cv::Mat& src2, const std::vector<std::pair<cv::Point2f, cv::Point2f>>& vecMatches, std::string name, int vid, cv::Scalar color)
	{
		cv::Rect uRect(0, 0, src1.cols, src1.rows);
		cv::Rect lRect(0, src1.rows, src1.cols, src1.rows);
		res = cv::Mat::zeros(src1.rows * 2, src1.cols, src1.type());
		src1.copyTo(res(uRect));
		src2.copyTo(res(lRect));
		cv::Point2f lpt(0, src1.rows);
		for (auto pair : vecMatches) {
			auto pt1 = pair.first;
			auto pt2 = pair.second;
			cv::line(res, pt1, pt2 + lpt, color, 3);
			cv::circle(res, pt1, 5, cv::Scalar(0, 0, 255), 2);
			cv::circle(res, pt2+lpt, 5, cv::Scalar(0, 0, 255), 2);
		}
		if (vid < 0)
			return;
		cv::Mat vis1 = res(uRect);
		cv::Mat vis2 = res(lRect);
		
		VisualizeImage(name, vis1, vid);
		VisualizeImage(name, vis2, vid+1);
	}
	//t�� �� Ʈ��ŷ ���
	//f�� �� ������ ���
	//������ �ð�ȭ, �������� ��� ��ġ ����ϱ�
	void SLAM::RegistVisualData(std::string mapName, std::string keyword, const cv::Mat& data) {
		auto pMap = GetMap(mapName);
		pMap->mpVisualizer->RegisterVisualData(keyword, data);
	}
	void SLAM::VisualizeImage(std::string mapName, const cv::Mat& src, int vid) {
		//auto pMap = GetMap(mapName);
		auto pMap = mpMapManager->GetCurrentMap();
		cv::Mat dst;
		pMap->mpVisualizer->ResizeImage(src, dst);
		if (dst.channels() == 1) {
			cv::cvtColor(dst, dst, cv::COLOR_GRAY2BGR);
			dst.convertTo(dst, CV_8UC3);
		}
		pMap->mpVisualizer->SetOutputImage(dst, vid);
	}

	/*
	void SLAM::UpdateTrackingTime(float ts){
		std::unique_lock<std::mutex> lock(mMutexTrackingTime);
		nTotalTrack++;
		fSumTrack += ts;
		fSumTrack2 += (ts*ts);
	}
	void SLAM::UpdateRelocTime(float ts){
		std::unique_lock<std::mutex> lock(mMutexRelocTime);
		nTotalReloc++;
		fSumReloc += ts;
		fSumReloc2 += (ts*ts);
	}
	void SLAM::UpdateMappingTime(float ts){
		std::unique_lock<std::mutex> lock(mMutexMappingTime);
		nTotalMapping++;
		fSumMapping += ts;
		fSumMapping2 += (ts*ts);
	}
	*/
	
	void SLAM::Save(std::string path,ConcurrentVector<std::string>& data, std::string header) {
		{
			auto vecDatas = data.get();
			std::ofstream file;
			file.open(path, std::ios::app);
			std::stringstream ss;
			ss << header << std::endl;
			for (int i = 0, N = vecDatas.size(); i < N; i++) {
				ss << vecDatas[i];
			}
			file.write(ss.str().c_str(), ss.str().size());
			file.close();
			data.Clear();
		}
	}

	void SLAM::SaveProcessingTime() {
		
		{
			std::ofstream file;
			std::stringstream ss;
			ss << "../bin/time/volatency.csv";
			file.open(ss.str(), std::ios::app);

			ss.str("");
			auto vecDatas = EvaluationVirtualObjectLatency.get();
			for (int i = 0, N = vecDatas.size(); i < N; i++) {
				ss << vecDatas[i];
			}
			file.write(ss.str().c_str(), ss.str().size());
			file.close();
			EvaluationVirtualObjectLatency.Clear();
		}
		{
			std::ofstream file;
			std::stringstream ss;
			ss << "../bin/time/latency.csv";
			file.open(ss.str(), std::ios::app);

			ss.str("");
			auto vecDatas = EvaluationLatency.get();
			for (int i = 0, N = vecDatas.size(); i < N; i++) {
				ss << vecDatas[i];
			}
			file.write(ss.str().c_str(), ss.str().size());
			file.close();
			EvaluationLatency.Clear();
		}
		{
			// 2026-07-17 [수정]
			//   기존 코드는 EvaluationTraffic 을 traffic.csv 로 덤프했으나
			//   `EvaluationTraffic.push_back` 이 트리 어디에도 없어서 항상 빈 파일이었다.
			//   → 논문 트래픽 표를 만든 코드 경로가 현재 트리에 없었음(재현성 구멍).
			//   실제 계측은 WebAPI::Send (모든 HTTP 트래픽의 단일 관문) 에 건 TrafficMeter 가 한다.
			TrafficMeter::Dump("../bin/time/traffic.csv");
			TrafficMeter::DumpSummary("../bin/time/traffic_summary.csv");

			// 레거시 경로 유지 (누군가 나중에 push_back 하면 같이 나가도록)
			auto vecDatas = EvaluationTraffic.get();
			if (!vecDatas.empty()) {
				std::ofstream file("../bin/time/traffic_legacy.csv", std::ios::app);
				std::stringstream ss;
				for (int i = 0, N = vecDatas.size(); i < N; i++) ss << vecDatas[i];
				file.write(ss.str().c_str(), ss.str().size());
				file.close();
				EvaluationTraffic.Clear();
			}
		}
		return;
	}
	
	void SLAM::SaveTrajectory(std::string path, std::string mapname) {
		{
			auto pMap = GetMap(mapname);
			auto vpKFs = pMap->GetAllKeyFrames();

			std::ofstream file;
			file.open(path, std::ios::app);
			for (int i = 0; i < vpKFs.size(); i++) {
				auto pKF = vpKFs[i];
				if (pKF->isBad())
					continue;
				cv::Mat R = pKF->GetRotation();
				cv::Mat t = pKF->GetTranslation();
				R = R.t(); //inverse
				t = -R * t;  //camera center
				std::vector<float> q = Converter::toQuaternion(R);
				file << std::setprecision(16) << pKF->mdTimeStamp << std::setprecision(7) << " " << t.at<float>(0) << " " << t.at<float>(1) << " " << t.at<float>(2)
					<< " " << q[0] << " " << q[1] << " " << q[2] << " " << q[3] << std::endl;
			}
			//file.write(ss.str().c_str(), ss.str().size());
			file.close();
		}
		return;
		auto pUser = this->GetUser(path);
		if (!pUser)
			return;
		if (!pUser->mbSaveTrajectory)
			return;
		pUser->mnUsed++;

		std::stringstream ssPath;
		ssPath << "../bin/trajectory/" << pUser->mapName;
		
		int resPath = _access(ssPath.str().c_str(), 0);
		if (resPath == -1)
			_mkdir(ssPath.str().c_str());

		

		int nMapQuality = MapQuality.Get(pUser->mapName);
		int nUserQuality = pUser->mnQuality;

		if (pUser->mbAsyncTest) {
			ssPath << "/" << pUser->mapName << "_TrackingTest_" << pUser->mnQuality;
		}
		else {
			ssPath << "/" << pUser->mapName << "_" << pUser->mnQuality;
		}
		/*if (nMapQuality != nUserQuality && user->mbDeviceTracking) {
			ssPath << "/" << user->mapName << "_TrackingTest_" << user->mnQuality;
		}
		else {
			ssPath << "/" << user->mapName << "_" << user->mnQuality;
		}*/
		
		resPath = _access(ssPath.str().c_str(), 0);
		if (resPath == -1)
			_mkdir(ssPath.str().c_str());

		__time64_t long_time;
		_time64(&long_time);
		struct tm newtime;
		_localtime64_s(&newtime, &long_time);

		auto pMap = GetMap(pUser->mapName);
		auto vpKFs =  pMap->GetAllKeyFrames();

		std::stringstream ss;
		ss <<ssPath.str()<< "/" << pUser->userName<<"_"<< pUser->mnSkip<<(pUser->mbMapping?("_MAPPING_"):("_TRACKING_"))<< newtime.tm_year + 1900 <<"_"<< newtime.tm_mon+1<<"_"<< newtime.tm_mday<<"_"<< newtime.tm_hour<<"_"<< newtime.tm_min<<"_"<<newtime.tm_sec<< ".txt";
		std::ofstream f;
		f.open(ss.str().c_str());
		f << std::fixed;
		
		if (pUser->mbMapping) {
			for (int i = 0; i < vpKFs.size(); i++) {
				auto pKF = vpKFs[i];

				cv::Mat R = pKF->GetRotation();
				cv::Mat t = pKF->GetTranslation();
				R = R.t(); //inverse
				t = -R*t;  //camera center
				std::vector<float> q = Converter::toQuaternion(R);
				f << std::setprecision(6) << pKF->mdTimeStamp << std::setprecision(7) << " " << t.at<float>(0) << " " << t.at<float>(1) << " " << t.at<float>(2)
					<< " " << q[0] << " " << q[1] << " " << q[2] << " " << q[3] << std::endl;
			}
		}
		else{
			for (int i = 0; i < pUser->vecTrajectories.size(); i += 2) {
				cv::Mat R = pUser->vecTrajectories[i].rowRange(0, 3).colRange(0, 3);
				cv::Mat t = pUser->vecTrajectories[i].rowRange(0, 3).col(3);
				R = R.t(); //inverse
				t = -R*t;  //camera center
				std::vector<float> q = Converter::toQuaternion(R);
				f << std::setprecision(6) << pUser->vecTimestamps[i] << std::setprecision(7) << " " << t.at<float>(0) << " " << t.at<float>(1) << " " << t.at<float>(2)
					<< " " << q[0] << " " << q[1] << " " << q[2] << " " << q[3] << std::endl;
			}
		}
		f.close();

		if (pUser->mbDeviceTracking) {
			std::stringstream ss;
			ss << ssPath.str() << "/" << pUser->userName << "_" << pUser->mnSkip << "_DEVICE_" << newtime.tm_year + 1900 << "_" << newtime.tm_mon + 1 << "_" << newtime.tm_mday << "_" << newtime.tm_hour << "_" << newtime.tm_min << "_" << newtime.tm_sec << ".txt";
			std::ofstream f;
			f.open(ss.str().c_str());
			f << std::fixed;

			auto vecTrajectories = pUser->mvDeviceTrajectories.get();
			auto vecTimestamps = pUser->mvDeviceTimeStamps.get();
			
			for (int i = 0; i < vecTrajectories.size(); i+=10) {
				
				cv::Mat R = vecTrajectories[i].rowRange(0, 3);
				cv::Mat t = vecTrajectories[i].row(3).t();
				R = R.t(); //inverse
				t = -R*t;  //camera center
				std::vector<float> q = Converter::toQuaternion(R);
				f << std::setprecision(6) << vecTimestamps[i] << std::setprecision(7) << " " << t.at<float>(0) << " " << t.at<float>(1) << " " << t.at<float>(2)
					<< " " << q[0] << " " << q[1] << " " << q[2] << " " << q[3] << std::endl;
			}
			f.close();
		}
		pUser->mnUsed--;
	}
	void SLAM::AddMap(std::string name, Map* pMap) {
		if(CheckUser(name))
			mpMapManager->AddMap(name, pMap);
		//Maps.Update(name, pMap);
		/*std::unique_lock<std::mutex> lock(mMutexMapList);
		mmpMapList[name] = pMap;*/
	}
	Map* SLAM::GetMap(std::string name) {
		if (CheckUser(name)) {
			return mpMapManager->GetMap(name);
		}
		return mpMapManager->GetCurrentMap();
	}
	//���� ����� ���� ����
	void SLAM::RemoveMap(std::string name) {
		if (CheckUser(name))
			mpMapManager->EraseMap(name);
	}
}
