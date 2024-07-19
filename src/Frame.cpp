#include <Frame.h>
#include <MapPoint.h>
#include <Camera.h>
#include <CameraPose.h>
#include <FeatureDetector.h>
#include <ORBDetector.h>
#include <Converter.h>
#include <Utils.h>

namespace EdgeSLAM {
	Frame::Frame(){}
	Frame::Frame(const Frame &frame):
		mnFrameID(frame.mnFrameID), mdTimeStamp(frame.mdTimeStamp), mpCamPose(frame.mpCamPose), mpCamera(frame.mpCamera),
		K(frame.K), D(frame.D), InvK(frame.InvK),fx(frame.fx), fy(frame.fy), cx(frame.cx), cy(frame.cy), invfx(frame.invfx), invfy(frame.invfy), mbf(frame.mbf), mb(frame.mb), mThDepth(frame.mThDepth),
		mnMinX(frame.mnMinX), mnMaxX(frame.mnMaxX), mnMinY(frame.mnMinY), mnMaxY(frame.mnMaxY), mfGridElementWidthInv(frame.mfGridElementWidthInv), mfGridElementHeightInv(frame.mfGridElementHeightInv),
		FRAME_GRID_COLS(frame.FRAME_GRID_COLS), FRAME_GRID_ROWS(frame.FRAME_GRID_ROWS), mbDistorted(frame.mbDistorted),
		mnScaleLevels(frame.mnScaleLevels), mfScaleFactor(frame.mfScaleFactor),
		mfLogScaleFactor(frame.mfLogScaleFactor),
		mvScaleFactors(frame.mvScaleFactors), mvInvScaleFactors(frame.mvInvScaleFactors),
		mvLevelSigma2(frame.mvLevelSigma2), mvInvLevelSigma2(frame.mvInvLevelSigma2), mnShared(0)
	{
		
	}
	//STEREO
	Frame::Frame(const cv::Mat& imLeft, const cv::Mat& imRight, Camera* pCam, int id, float bf, double time_stamp) 
		:mnFrameID(id), mdTimeStamp(time_stamp), mpCamera(pCam),
		K(pCam->K), D(pCam->D), InvK(pCam->Kinv), fx(pCam->fx), fy(pCam->fy), cx(pCam->cx), cy(pCam->cy), invfx(pCam->invfx), invfy(pCam->invfy), mbf(pCam->mbf), mThDepth(pCam->mThDepth), mb(pCam->mb),
		mnMinX(pCam->u_min), mnMaxX(pCam->u_max), mnMinY(pCam->v_min), mnMaxY(pCam->v_max), mfGridElementWidthInv(pCam->mfGridElementWidthInv), mfGridElementHeightInv(pCam->mfGridElementHeightInv),
		FRAME_GRID_COLS(pCam->mnGridCols), FRAME_GRID_ROWS(pCam->mnGridRows), mbDistorted(pCam->bDistorted),
		mnScaleLevels(Detector->mnScaleLevels), mfScaleFactor(Detector->mfScaleFactor), mfLogScaleFactor(Detector->mfLogScaleFactor), mvScaleFactors(Detector->mvScaleFactors), mvInvScaleFactors(Detector->mvInvScaleFactors), mvLevelSigma2(Detector->mvLevelSigma2), mvInvLevelSigma2(Detector->mvInvLevelSigma2)
	{
		mpCamPose = new CameraPose();
		std::vector<cv::Mat> vLeftPyramid, vRightPyramid;
		Detector->detectAndCompute(imLeft, cv::Mat(), mvKeys, mDescriptors, vLeftPyramid);
		Detector->detectAndCompute(imRight, cv::Mat(), mvRightKeys, mRightDescriptors, vRightPyramid);
		N = mvKeys.size();

		if (mbDistorted)
			UndistortKeyPoints();
		else
			mvKeysUn = mvKeys;
		
		ComputeStereoMatches(vLeftPyramid, vRightPyramid);

		mGrid = new std::vector<size_t>*[FRAME_GRID_COLS];
		for (int i = 0; i < FRAME_GRID_COLS; i++)
			mGrid[i] = new std::vector<size_t>[FRAME_GRID_ROWS];

		AssignFeaturesToGrid();
	}
	//RGBD
	Frame::Frame(const cv::Mat& imGray, const cv::Mat& imDepth, Camera* pCam, int id, double time_stamp)
		:mnFrameID(id), mdTimeStamp(time_stamp), mpCamera(pCam),
		K(pCam->K), D(pCam->D), InvK(pCam->Kinv), fx(pCam->fx), fy(pCam->fy), cx(pCam->cx), cy(pCam->cy), invfx(pCam->invfx), invfy(pCam->invfy), mbf(pCam->mbf), mThDepth(pCam->mThDepth), mb(pCam->mb),
		mnMinX(pCam->u_min), mnMaxX(pCam->u_max), mnMinY(pCam->v_min), mnMaxY(pCam->v_max), mfGridElementWidthInv(pCam->mfGridElementWidthInv), mfGridElementHeightInv(pCam->mfGridElementHeightInv), 
		FRAME_GRID_COLS(pCam->mnGridCols), FRAME_GRID_ROWS(pCam->mnGridRows), mbDistorted(pCam->bDistorted),
		mnScaleLevels(Detector->mnScaleLevels), mfScaleFactor(Detector->mfScaleFactor), mfLogScaleFactor(Detector->mfLogScaleFactor), mvScaleFactors(Detector->mvScaleFactors), mvInvScaleFactors(Detector->mvInvScaleFactors), mvLevelSigma2(Detector->mvLevelSigma2), mvInvLevelSigma2(Detector->mvInvLevelSigma2)
	{
		mpCamPose = new CameraPose();
		Detector->detectAndCompute(imGray, cv::Mat(), mvKeys, mDescriptors);

		N = mvKeys.size();

		if (mbDistorted)
			UndistortKeyPoints();
		else
			mvKeysUn = mvKeys;
		ComputeStereoFromRGBD(imDepth);

		mGrid = new std::vector<size_t>*[FRAME_GRID_COLS];
		for (int i = 0; i < FRAME_GRID_COLS; i++)
			mGrid[i] = new std::vector<size_t>[FRAME_GRID_ROWS];

		AssignFeaturesToGrid();
	}

	//RGB
	Frame::Frame(const cv::Mat& imGray, Camera* pCam, int id, double time_stamp):mnFrameID(id), mdTimeStamp(time_stamp), mpCamera(pCam),
		K(pCam->K), D(pCam->D), InvK(pCam->Kinv), fx(pCam->fx),fy(pCam->fy), cx(pCam->cx), cy(pCam->cy), invfx(pCam->invfx), invfy(pCam->invfy), mbf(pCam->mbf), mThDepth(pCam->mThDepth), mb(pCam->mb),
		mnMinX(pCam->u_min), mnMaxX(pCam->u_max), mnMinY(pCam->v_min), mnMaxY(pCam->v_max), mfGridElementWidthInv(pCam->mfGridElementWidthInv), mfGridElementHeightInv(pCam->mfGridElementHeightInv), FRAME_GRID_COLS(pCam->mnGridCols), FRAME_GRID_ROWS(pCam->mnGridRows), mbDistorted(pCam->bDistorted),
		mnScaleLevels(Detector->mnScaleLevels), mfScaleFactor(Detector->mfScaleFactor), mfLogScaleFactor(Detector->mfLogScaleFactor), mvScaleFactors(Detector->mvScaleFactors), mvInvScaleFactors(Detector->mvInvScaleFactors), mvLevelSigma2(Detector->mvLevelSigma2), mvInvLevelSigma2(Detector->mvInvLevelSigma2)
	{
		mpCamPose = new CameraPose();
		Detector->detectAndCompute(imGray, cv::Mat(), mvKeys, mDescriptors);
		
		N = mvKeys.size();

		if (mbDistorted)
			UndistortKeyPoints();
		else
			mvKeysUn = mvKeys;

		mvuRight = std::vector<float>(N, -1);
		mvDepth = std::vector<float>(N, -1);

		mGrid = new std::vector<size_t>*[FRAME_GRID_COLS];
		for (int i = 0; i < FRAME_GRID_COLS; i++)
			mGrid[i] = new std::vector<size_t>[FRAME_GRID_ROWS];
		
		AssignFeaturesToGrid();
	}
	Frame::~Frame(){
		for (int i = 0; i < FRAME_GRID_COLS; i++)
		{
			for (int j = 0; j < FRAME_GRID_ROWS; j++)
			{
				std::vector<size_t>().swap(mGrid[i][j]);
			}
			delete[] mGrid[i];
		}
		delete[] mGrid;
		/*
		delete mGrid;*/
		//delete mpCamPose;
		//mpCamera = nullptr;
				
		std::vector<float>().swap(mvScaleFactors);
		std::vector<float>().swap(mvInvScaleFactors);
		std::vector<float>().swap(mvLevelSigma2);
		std::vector<float>().swap(mvInvLevelSigma2);
		std::vector<cv::KeyPoint>().swap(mvKeys);
		std::vector<cv::KeyPoint>().swap(mvKeysUn);
		std::vector<MapPoint*>().swap(mvpMapPoints);
		std::set<MapPoint*>().swap(mspMapPoints);
		std::vector<TrackPoint*>().swap(mvpTrackPoints);
		std::vector<bool>().swap(mvbOutliers);
		mDescriptors.release();
	}
	bool Frame::is_in_frustum(MapPoint* pMP, TrackPoint* pTP, float viewingCosLimit) {
		
		cv::Mat P = pMP->GetWorldPos();
		cv::Mat Rw = mpCamPose->GetRotation();
		cv::Mat tw = mpCamPose->GetTranslation();
		cv::Mat Ow = mpCamPose->GetCameraCenter();

		// 3D in camera coordinates
		const cv::Mat Pc = Rw*P + tw;
		const float &PcX = Pc.at<float>(0);
		const float &PcY = Pc.at<float>(1);
		const float &PcZ = Pc.at<float>(2);

		// Check positive depth
		if (PcZ<0.0f)
			return false;

		// Project in image and check it is not outside
		const float invz = 1.0f / PcZ;
		const float u = fx*PcX*invz + cx;
		const float v = fy*PcY*invz + cy;

		if (u<mnMinX || u>mnMaxX || v < mnMinY || v > mnMaxY)
			return false;

		// Check distance is in the scale invariance region of the MapPoint
		const float maxDistance = pMP->GetMaxDistanceInvariance();
		const float minDistance = pMP->GetMinDistanceInvariance();
		const cv::Mat PO = P - Ow;
		const float dist = cv::norm(PO);

		if (dist<minDistance || dist>maxDistance)
			return false;

		// Check viewing angle
		cv::Mat Pn = pMP->GetNormal();
		const float viewCos = PO.dot(Pn) / dist;

		if (viewCos<viewingCosLimit)
			return false;

		//// Predict scale in the image
		const int nPredictedLevel = pMP->PredictScale(dist, this);
		
		pTP->mbTrackInView = true;
		pTP->mTrackProjX = u;
		pTP->mTrackProjY = v;
		pTP->mnTrackScaleLevel = nPredictedLevel;
		pTP->mTrackViewCos = viewCos;
				
		return true;
	}
	bool Frame::is_in_frustum(MapPoint* pMP, float viewingCosLimit) {

		// 3D in absolute coordinates
		cv::Mat P = pMP->GetWorldPos();

		cv::Mat Rw = mpCamPose->GetRotation();
		cv::Mat tw = mpCamPose->GetTranslation();
		cv::Mat Ow = mpCamPose->GetCameraCenter();

		// 3D in camera coordinates
		const cv::Mat Pc = Rw*P + tw;
		const float &PcX = Pc.at<float>(0);
		const float &PcY = Pc.at<float>(1);
		const float &PcZ = Pc.at<float>(2);

		// Check positive depth
		if (PcZ<0.0f)
			return false;

		// Project in image and check it is not outside
		const float invz = 1.0f / PcZ;
		const float u = fx*PcX*invz + cx;
		const float v = fy*PcY*invz + cy;
		
		if (u<mnMinX || u>mnMaxX || v < mnMinY || v > mnMaxY)
			return false;

		// Check distance is in the scale invariance region of the MapPoint
		const float maxDistance = pMP->GetMaxDistanceInvariance();
		const float minDistance = pMP->GetMinDistanceInvariance();
		const cv::Mat PO = P - Ow;
		const float dist = cv::norm(PO);

		if (dist<minDistance || dist>maxDistance)
			return false;

		// Check viewing angle
		cv::Mat Pn = pMP->GetNormal();
		const float viewCos = PO.dot(Pn) / dist;

		if (viewCos<viewingCosLimit)
			return false;

		//// Predict scale in the image
		//const int nPredictedLevel = pMP->PredictScale(dist, this);

		//// Data used by the tracking
		//pMP->mbTrackInView = true;
		//pMP->mTrackProjX = u;
		//pMP->mTrackProjY = v;
		//pMP->mnTrackScaleLevel = nPredictedLevel;
		//pMP->mTrackViewCos = viewCos;

		return true;
	}

	bool Frame::is_in_image(float x, float y, float z){
		return mpCamera->is_in_image(x, y, z);
	}
	void Frame::reset_map_points(){

		std::vector<MapPoint*>().swap(mvpMapPoints);
		std::vector<TrackPoint*>().swap(mvpTrackPoints);
		std::vector<bool>().swap(mvbOutliers);

		mvpMapPoints = std::vector<MapPoint*>(mvKeysUn.size(), nullptr);
		mvpTrackPoints = std::vector<TrackPoint*>(mvKeysUn.size(), nullptr);
		mvbOutliers = std::vector<bool>(mvKeysUn.size(), false);
	}

	void Frame::check_replaced_map_points() {
		for (int i = 0; i < N; i++) {
			auto pMP = mvpMapPoints[i];
			if (pMP) {
				auto pMPrep = pMP->GetReplaced();
				if (pMPrep)
					mvpMapPoints[i] = pMPrep;
			}
		}
	}
	
	void Frame::ComputeBoW()
	{
		if (mBowVec.empty())
		{
			std::vector<cv::Mat> vCurrentDesc = Converter::toDescriptorVector(mDescriptors);
			mpVoc->transform(vCurrentDesc, mBowVec, mFeatVec, 4);  // 5 is better
		}
	}

	cv::Mat Frame::UnprojectStereo(const int& i, const cv::Mat& R, const cv::Mat& t)
	{
		const float z = mvDepth[i];
		const float u = mvKeysUn[i].pt.x;
		const float v = mvKeysUn[i].pt.y;
		const float x = (u - cx) * z * invfx;
		const float y = (v - cy) * z * invfy;
		cv::Mat x3Dc = (cv::Mat_<float>(3, 1) << x, y, z);
		return R * x3Dc + t;
	}

	void Frame::SetPose(const cv::Mat &Tcw) {
		mpCamPose->SetPose(Tcw);
	}
	cv::Mat Frame::GetPose(){
		return mpCamPose->GetPose();
	}
	cv::Mat Frame::GetPoseInverse(){
		return mpCamPose->GetInversePose();
	}
	cv::Mat Frame::GetCameraCenter(){
		return mpCamPose->GetCameraCenter();
	}
	cv::Mat Frame::GetRotation(){
		return mpCamPose->GetRotation();
	}
	cv::Mat Frame::GetTranslation(){
		return mpCamPose->GetTranslation();
	}

	std::vector<size_t> Frame::GetFeaturesInArea(const float &x, const float  &y, const float  &r, const int minLevel, const int maxLevel)const{
		std::vector<size_t> vIndices;
		vIndices.reserve(N);

		const int nMinCellX = std::max(0, (int)floor((x - mnMinX - r)*mfGridElementWidthInv));
		if (nMinCellX >= FRAME_GRID_COLS)
			return vIndices;

		const int nMaxCellX = std::min((int)FRAME_GRID_COLS - 1, (int)ceil((x - mnMinX + r)*mfGridElementWidthInv));
		if (nMaxCellX<0)
			return vIndices;

		const int nMinCellY = std::max(0, (int)floor((y - mnMinY - r)*mfGridElementHeightInv));
		if (nMinCellY >= FRAME_GRID_ROWS)
			return vIndices;

		const int nMaxCellY = std::min((int)FRAME_GRID_ROWS - 1, (int)ceil((y - mnMinY + r)*mfGridElementHeightInv));
		if (nMaxCellY<0)
			return vIndices;

		const bool bCheckLevels = (minLevel>0) || (maxLevel >= 0);
		bool bCheckMinLevel = minLevel > 0;
		bool bCheckMaxLevel = maxLevel >= 0;

		for (int ix = nMinCellX; ix <= nMaxCellX; ix++)
		{
			for (int iy = nMinCellY; iy <= nMaxCellY; iy++)
			{
				const std::vector<size_t> vCell = mGrid[ix][iy];
				if (vCell.empty())
					continue;

				for (size_t j = 0, jend = vCell.size(); j<jend; j++)
				{
					const cv::KeyPoint &kpUn = mvKeysUn[vCell[j]];
					if(bCheckMinLevel && kpUn.octave<minLevel)
						continue;
					if (bCheckMaxLevel && kpUn.octave > maxLevel)
						continue;

					const float distx = kpUn.pt.x - x;
					const float disty = kpUn.pt.y - y;

					if (fabs(distx)<r && fabs(disty)<r)
						vIndices.push_back(vCell[j]);
				}
			}
		}

		return vIndices;
	}

	void Frame::ComputeStereoMatches(const std::vector<cv::Mat>& vLeftPyramid, const std::vector<cv::Mat>& vRightPyramid)
	{
		mvuRight = std::vector<float>(N, -1.0f);
		mvDepth = std::vector<float>(N, -1.0f);

		//const int thOrbDist = (Detector->max_descriptor_distance + Detector->min_descriptor_distance) / 2;
		const int thOrbDist = Detector->max_descriptor_distance;

		const int nRows = mpCamera->mnHeight;
		
		//Assign keypoints to row table
		std::vector<std::vector<size_t> > vRowIndices(nRows, std::vector<size_t>());

		for (int i = 0; i < nRows; i++)
			vRowIndices[i].reserve(200);

		const int Nr = mvRightKeys.size();

		for (int iR = 0; iR < Nr; iR++)
		{
			const cv::KeyPoint& kp = mvRightKeys[iR];
			const float& kpY = kp.pt.y;
			const float r = 2.0f * mvScaleFactors[mvRightKeys[iR].octave];
			const int maxr = ceil(kpY + r);
			const int minr = floor(kpY - r);

			for (int yi = minr; yi <= maxr; yi++)
				vRowIndices[yi].push_back(iR);
		}

		// Set limits for search
		const float minZ = mb;
		const float minD = 0;
		const float maxD = mbf / minZ;

		// For each left keypoint search a match in the right image
		std::vector<std::pair<int, int> > vDistIdx;
		vDistIdx.reserve(N);

		for (int iL = 0; iL < N; iL++)
		{
			const cv::KeyPoint& kpL = mvKeys[iL];
			const int& levelL = kpL.octave;
			const float& vL = kpL.pt.y;
			const float& uL = kpL.pt.x;

			const std::vector<size_t>& vCandidates = vRowIndices[vL];

			if (vCandidates.empty())
				continue;

			const float minU = uL - maxD;
			const float maxU = uL - minD;

			if (maxU < 0)
				continue;

			int bestDist = Detector->max_descriptor_distance;
			size_t bestIdxR = 0;

			const cv::Mat& dL = mDescriptors.row(iL);

			// Compare descriptor to right keypoints
			for (size_t iC = 0; iC < vCandidates.size(); iC++)
			{
				const size_t iR = vCandidates[iC];
				const cv::KeyPoint& kpR = mvRightKeys[iR];

				if (kpR.octave<levelL - 1 || kpR.octave>levelL + 1)
					continue;

				const float& uR = kpR.pt.x;

				if (uR >= minU && uR <= maxU)
				{
					const cv::Mat& dR = mRightDescriptors.row(iR);
					const int dist = Utils::CalcBinaryDescriptor(dL, dR);

					if (dist < bestDist)
					{
						bestDist = dist;
						bestIdxR = iR;
					}
				}
			}
			
			// Subpixel match by correlation
			if (bestDist < thOrbDist)
			{
				// coordinates in image pyramid at keypoint scale
				const float uR0 = mvRightKeys[bestIdxR].pt.x;
				const float scaleFactor = mvInvScaleFactors[kpL.octave];
				const float scaleduL = round(kpL.pt.x * scaleFactor);
				const float scaledvL = round(kpL.pt.y * scaleFactor);
				const float scaleduR0 = round(uR0 * scaleFactor);

				// sliding window search
				const int w = 5;
				cv::Mat IL = vLeftPyramid[kpL.octave].rowRange(scaledvL - w, scaledvL + w + 1).colRange(scaleduL - w, scaleduL + w + 1);
				IL.convertTo(IL, CV_32F);
				IL = IL - IL.at<float>(w, w) * cv::Mat::ones(IL.rows, IL.cols, CV_32F);

				int bestDist = INT_MAX;
				int bestincR = 0;
				const int L = 5;
				std::vector<float> vDists;
				vDists.resize(2 * L + 1);

				const float iniu = scaleduR0 + L - w;
				const float endu = scaleduR0 + L + w + 1;
				if (iniu < 0 || endu >= vRightPyramid[kpL.octave].cols)
					continue;

				for (int incR = -L; incR <= +L; incR++)
				{
					cv::Mat IR = vRightPyramid[kpL.octave].rowRange(scaledvL - w, scaledvL + w + 1).colRange(scaleduR0 + incR - w, scaleduR0 + incR + w + 1);
					IR.convertTo(IR, CV_32F);
					IR = IR - IR.at<float>(w, w) * cv::Mat::ones(IR.rows, IR.cols, CV_32F);

					float dist = cv::norm(IL, IR, cv::NORM_L1);
					if (dist < bestDist)
					{
						bestDist = dist;
						bestincR = incR;
					}

					vDists[L + incR] = dist;
				}

				if (bestincR == -L || bestincR == L)
					continue;

				// Sub-pixel match (Parabola fitting)
				const float dist1 = vDists[L + bestincR - 1];
				const float dist2 = vDists[L + bestincR];
				const float dist3 = vDists[L + bestincR + 1];

				const float deltaR = (dist1 - dist3) / (2.0f * (dist1 + dist3 - 2.0f * dist2));

				if (deltaR < -1 || deltaR>1)
					continue;

				// Re-scaled coordinate
				float bestuR = mvScaleFactors[kpL.octave] * ((float)scaleduR0 + (float)bestincR + deltaR);

				float disparity = (uL - bestuR);

				if (disparity >= minD && disparity < maxD)
				{
					if (disparity <= 0)
					{
						disparity = 0.01;
						bestuR = uL - 0.01;
					}
					mvDepth[iL] = mbf / disparity;
					mvuRight[iL] = bestuR;
					vDistIdx.push_back(std::pair<int, int>(bestDist, iL));
				}
			}
		}

		sort(vDistIdx.begin(), vDistIdx.end());
		const float median = vDistIdx[vDistIdx.size() / 2].first;
		const float thDist = 1.5f * 1.4f * median;

		for (int i = vDistIdx.size() - 1; i >= 0; i--)
		{
			if (vDistIdx[i].first < thDist)
				break;
			else
			{
				mvuRight[vDistIdx[i].second] = -1;
				mvDepth[vDistIdx[i].second] = -1;
			}
		}
	}

	void Frame::ComputeStereoFromRGBD(const cv::Mat& imDepth)
	{
		mvuRight = std::vector<float>(N, -1);
		mvDepth = std::vector<float>(N, -1);

		for (int i = 0; i < N; i++)
		{
			const cv::KeyPoint& kp = mvKeys[i];
			const cv::KeyPoint& kpU = mvKeysUn[i];

			const float& v = kp.pt.y;
			const float& u = kp.pt.x;

			const float d = imDepth.at<float>(v, u);

			if (d > 0)
			{
				mvDepth[i] = d;
				mvuRight[i] = kpU.pt.x - mbf / d;
			}
		}
	}

	void Frame::UndistortKeyPoints(){
		cv::Mat mat(N, 2, CV_32F);
		for (int i = 0; i<N; i++)
		{
			mat.at<float>(i, 0) = mvKeys[i].pt.x;
			mat.at<float>(i, 1) = mvKeys[i].pt.y;
		}

		// Undistort points
		mat = mat.reshape(2);
		cv::undistortPoints(mat, mat, K, D, cv::Mat(), K);
		mat = mat.reshape(1);

		// Fill undistorted keypoint vector
		mvKeysUn.resize(N);
		for (int i = 0; i<N; i++)
		{
			cv::KeyPoint kp = mvKeys[i];
			kp.pt.x = mat.at<float>(i, 0);
			kp.pt.y = mat.at<float>(i, 1);
			mvKeysUn[i] = kp;
		}
	}
	void Frame::AssignFeaturesToGrid(){
		int nReserve = 0.5f*N / (FRAME_GRID_COLS*FRAME_GRID_ROWS);
		for (unsigned int i = 0; i<FRAME_GRID_COLS; i++)
			for (unsigned int j = 0; j<FRAME_GRID_ROWS; j++)
				mGrid[i][j].reserve(nReserve);

		for (int i = 0; i<N; i++)
		{
			const cv::KeyPoint &kp = mvKeysUn[i];

			int nGridPosX, nGridPosY;
			if (PosInGrid(kp, nGridPosX, nGridPosY))
				mGrid[nGridPosX][nGridPosY].push_back(i);
		}
	}
	bool Frame::PosInGrid(const cv::KeyPoint &kp, int &posX, int &posY){
		posX = round((kp.pt.x - mnMinX)*mfGridElementWidthInv);
		posY = round((kp.pt.y - mnMinY)*mfGridElementHeightInv);

		if (posX<0 || posX >= FRAME_GRID_COLS || posY<0 || posY >= FRAME_GRID_ROWS)
			return false;

		return true;
	}

	void Frame::TurnOnFlag(unsigned char opt) {
		std::unique_lock<std::mutex>(mMutexFlag);
		mnFlag |= opt;
	}
	void Frame::TurnOffFlag(unsigned char opt) {
		std::unique_lock<std::mutex>(mMutexFlag);
		mnFlag &= ~opt;
	}
	bool Frame::CheckFlag(unsigned char opt) {
		std::unique_lock<std::mutex>(mMutexFlag);
		unsigned char flag = mnFlag & opt;
		return flag == opt;
	}
}